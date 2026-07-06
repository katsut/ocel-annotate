use std::cell::RefCell;

use chrono::{DateTime, Utc};
use ocel::AttrValue;
use ocel_annotate::annotate::Cache;
use ocel_annotate::client::{ClientError, HttpPost};
use ocel_annotate::{annotate, ChatClient, Task};
use ocel_etl::{StagingEvent, StagingLog};

fn ts(secs: i64) -> DateTime<Utc> {
    DateTime::from_timestamp(secs, 0).unwrap()
}

fn comment(id: &str, secs: i64, body: &str) -> StagingEvent {
    StagingEvent {
        id: id.into(),
        event_type: "comment".into(),
        time: ts(secs),
        attributes: vec![("body".into(), AttrValue::String(body.into()))],
        relations: vec![("t1".into(), "subject".into())],
    }
}

fn sample() -> ocel::Ocel {
    let mut staging = StagingLog::new();
    staging.upsert_object("t1", "issue");
    staging.add_event(comment("e1", 100, "thanks!"));
    staging.add_event(comment("e2", 200, "here is a stack trace"));
    staging.add_event(comment("e3", 300, "thanks!")); // duplicate text
    staging.add_event(StagingEvent {
        id: "e4".into(),
        event_type: "close".into(),
        time: ts(400),
        attributes: vec![],
        relations: vec![("t1".into(), "subject".into())],
    });
    staging.into_ocel().unwrap()
}

fn task() -> Task {
    serde_json::from_str(
        r#"{
          "name": "substance",
          "target": { "eventType": "comment", "attr": "body" },
          "labels": ["substantive", "social"],
          "instruction": "social = only thanks.",
          "writeAttr": "substance"
        }"#,
    )
    .unwrap()
}

/// Scripted transport: answers by simple rule, records how many calls hit it.
struct FakeLlm {
    calls: RefCell<usize>,
}

impl HttpPost for &FakeLlm {
    fn post(&self, _url: &str, body: &serde_json::Value) -> Result<(u16, String), ClientError> {
        *self.calls.borrow_mut() += 1;
        let user = body["messages"][1]["content"].as_str().unwrap();
        let mut answers = Vec::new();
        for line in user.lines() {
            if let Some(rest) = line.strip_prefix("--- item ") {
                let id: usize = rest.trim_end_matches(" ---").parse().unwrap();
                answers.push(id);
            }
        }
        // texts follow their headers; re-scan pairing header -> next line
        let mut labeled = Vec::new();
        let lines: Vec<&str> = user.lines().collect();
        let mut answer_index = 0;
        for (i, line) in lines.iter().enumerate() {
            if line.starts_with("--- item ") {
                let text = lines.get(i + 1).copied().unwrap_or("");
                let label = if text.contains("thanks") {
                    "social"
                } else {
                    "substantive"
                };
                labeled.push(format!(
                    "{{\"id\": {}, \"label\": \"{label}\"}}",
                    answers[answer_index]
                ));
                answer_index += 1;
            }
        }
        let content = format!("[{}]", labeled.join(","));
        let response = serde_json::json!({
            "choices": [{"message": {"content": content}}]
        });
        Ok((200, response.to_string()))
    }
}

#[test]
fn labels_land_as_attributes_with_provenance() {
    let fake = FakeLlm {
        calls: RefCell::new(0),
    };
    let client = ChatClient::new(&fake, "http://fake/v1", "test-model");
    let mut cache = Cache::default();
    let (log, report) = annotate(&task(), &client, &mut cache, sample(), 16, |_, _| {}).unwrap();

    assert_eq!(log.validate(), Ok(()));
    assert_eq!(report.targeted, 3);
    assert_eq!(report.labeled, 3);
    assert_eq!(report.unlabeled, 0);
    assert_eq!(report.label_counts.get("social"), Some(&2));
    assert_eq!(report.label_counts.get("substantive"), Some(&1));

    let e1 = log.events.iter().find(|e| e.id == "e1").unwrap();
    let substance = e1
        .attributes
        .iter()
        .find(|a| a.name == "substance")
        .unwrap();
    assert_eq!(substance.value, AttrValue::String("social".into()));
    let by = e1
        .attributes
        .iter()
        .find(|a| a.name == "substanceBy")
        .unwrap();
    assert_eq!(by.value, AttrValue::String("llm:test-model".into()));

    // the non-target close event is untouched
    let e4 = log.events.iter().find(|e| e.id == "e4").unwrap();
    assert!(e4.attributes.is_empty());

    // two distinct texts, one batch call
    assert_eq!(*fake.calls.borrow(), 1);
}

#[test]
fn cache_answers_repeat_runs_without_calls() {
    let fake = FakeLlm {
        calls: RefCell::new(0),
    };
    let client = ChatClient::new(&fake, "http://fake/v1", "test-model");
    let mut cache = Cache::default();
    annotate(&task(), &client, &mut cache, sample(), 16, |_, _| {}).unwrap();
    assert_eq!(*fake.calls.borrow(), 1);

    let (_, report) = annotate(&task(), &client, &mut cache, sample(), 16, |_, _| {}).unwrap();
    assert_eq!(*fake.calls.borrow(), 1); // no new calls
    assert_eq!(report.cache_hits, 2); // both distinct texts
    assert_eq!(report.labeled, 3);
}

/// A transport that answers garbage: events stay unlabeled and counted,
/// never mislabeled.
struct GarbageLlm;

impl HttpPost for &GarbageLlm {
    fn post(&self, _url: &str, _body: &serde_json::Value) -> Result<(u16, String), ClientError> {
        let response = serde_json::json!({
            "choices": [{"message": {"content": "I cannot help with that."}}]
        });
        Ok((200, response.to_string()))
    }
}

#[test]
fn unparseable_answers_leave_events_unlabeled() {
    let client = ChatClient::new(&GarbageLlm, "http://fake/v1", "test-model");
    let mut cache = Cache::default();
    let (log, report) = annotate(&task(), &client, &mut cache, sample(), 16, |_, _| {}).unwrap();
    assert_eq!(report.labeled, 0);
    assert_eq!(report.unlabeled, 3);
    assert!(log
        .events
        .iter()
        .all(|e| e.attributes.iter().all(|a| a.name != "substance")));
}
