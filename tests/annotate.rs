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

/// Embedding transport: "thanks"-ish texts embed near [1,0], technical texts
/// near [0,1] — regardless of length, unlike a prompted model distracted by
/// a gratitude opener.
struct FakeEmbedder;

impl HttpPost for &FakeEmbedder {
    fn post(&self, url: &str, body: &serde_json::Value) -> Result<(u16, String), ClientError> {
        assert!(url.ends_with("/embeddings"), "{url}");
        let inputs = body["input"].as_array().unwrap();
        let data: Vec<serde_json::Value> = inputs
            .iter()
            .enumerate()
            .map(|(index, text)| {
                let text = text.as_str().unwrap();
                let vector = if text.to_lowercase().contains("thanks") && text.len() < 40 {
                    [1.0, 0.1]
                } else {
                    [0.1, 1.0]
                };
                serde_json::json!({"index": index, "embedding": vector})
            })
            .collect();
        Ok((200, serde_json::json!({"data": data}).to_string()))
    }
}

fn embedding_task() -> Task {
    serde_json::from_str(
        r#"{
          "name": "substance-emb",
          "target": { "eventType": "comment", "attr": "body" },
          "labels": ["substantive", "social"],
          "stages": ["embedding"],
          "examples": {
            "social": ["thanks!", "thanks a lot"],
            "substantive": ["here is a stack trace", "the flag breaks on symlinks"]
          },
          "writeAttr": "substance"
        }"#,
    )
    .unwrap()
}

#[test]
fn embedding_mode_labels_by_nearest_example() {
    let client = ChatClient::new(&FakeEmbedder, "http://fake/v1", "embed-model");
    let mut cache = Cache::default();
    let (log, report) = annotate(
        &embedding_task(),
        &client,
        &mut cache,
        sample(),
        64,
        |_, _| {},
    )
    .unwrap();

    assert_eq!(report.labeled, 3);
    assert_eq!(report.label_counts.get("social"), Some(&2));
    assert_eq!(report.label_counts.get("substantive"), Some(&1));
    let e1 = log.events.iter().find(|e| e.id == "e1").unwrap();
    let by = e1
        .attributes
        .iter()
        .find(|a| a.name == "substanceBy")
        .unwrap();
    assert_eq!(by.value, AttrValue::String("embedding:embed-model".into()));
}

#[test]
fn embedding_mode_below_threshold_stays_unlabeled() {
    /// Everything embeds orthogonal to every prototype.
    struct Orthogonal;
    impl HttpPost for &Orthogonal {
        fn post(&self, _url: &str, body: &serde_json::Value) -> Result<(u16, String), ClientError> {
            let inputs = body["input"].as_array().unwrap();
            // prototypes come first in one call, texts in another; give
            // prototypes [1,0,0] and texts [0,0,1] by content
            let data: Vec<serde_json::Value> = inputs
                .iter()
                .enumerate()
                .map(|(index, text)| {
                    let vector = if text.as_str().unwrap().starts_with("proto") {
                        [1.0, 0.0, 0.0]
                    } else {
                        [0.0, 0.0, 1.0]
                    };
                    serde_json::json!({"index": index, "embedding": vector})
                })
                .collect();
            Ok((200, serde_json::json!({"data": data}).to_string()))
        }
    }

    let mut task = embedding_task();
    task.examples = [
        ("social".to_owned(), vec!["proto social".to_owned()]),
        ("substantive".to_owned(), vec!["proto tech".to_owned()]),
    ]
    .into_iter()
    .collect();
    let client = ChatClient::new(&Orthogonal, "http://fake/v1", "embed-model");
    let mut cache = Cache::default();
    let (_, report) = annotate(&task, &client, &mut cache, sample(), 64, |_, _| {}).unwrap();
    assert_eq!(report.labeled, 0);
    assert_eq!(report.unlabeled, 3);
}

/// A transport that must never be reached — rules are local.
struct NeverCalled;

impl HttpPost for &NeverCalled {
    fn post(&self, _url: &str, _body: &serde_json::Value) -> Result<(u16, String), ClientError> {
        panic!("the rules stage must not call the network");
    }
}

fn rules_task(stages: &str) -> Task {
    serde_json::from_str(&format!(
        r#"{{
          "name": "substance-rules",
          "target": {{ "eventType": "comment", "attr": "body" }},
          "labels": ["substantive", "social"],
          "stages": {stages},
          "patterns": {{ "social": ["(?i)^thanks[!. ]*$"] }},
          "examples": {{
            "social": ["thanks a lot"],
            "substantive": ["here is a stack trace", "the flag breaks on symlinks"]
          }},
          "writeAttr": "substance"
        }}"#
    ))
    .unwrap()
}

#[test]
fn rules_stage_is_local_and_exact() {
    let client = ChatClient::new(&NeverCalled, "http://fake/v1", "unused-model");
    let mut cache = Cache::default();
    let (log, report) = annotate(
        &rules_task(r#"["rules"]"#),
        &client,
        &mut cache,
        sample(),
        64,
        |_, _| {},
    )
    .unwrap();

    // "thanks!" x2 matched; the stack trace stays for a human
    assert_eq!(report.labeled, 2);
    assert_eq!(report.unlabeled, 1);
    assert_eq!(report.stage_counts.get("rules"), Some(&2));
    let e1 = log.events.iter().find(|e| e.id == "e1").unwrap();
    let by = e1
        .attributes
        .iter()
        .find(|a| a.name == "substanceBy")
        .unwrap();
    assert_eq!(by.value, AttrValue::String("rules".into()));
}

#[test]
fn cascade_hands_the_remainder_to_the_next_stage() {
    let client = ChatClient::new(&FakeEmbedder, "http://fake/v1", "embed-model");
    let mut cache = Cache::default();
    let (log, report) = annotate(
        &rules_task(r#"["rules", "embedding"]"#),
        &client,
        &mut cache,
        sample(),
        64,
        |_, _| {},
    )
    .unwrap();

    assert_eq!(report.labeled, 3);
    assert_eq!(report.unlabeled, 0);
    assert_eq!(report.stage_counts.get("rules"), Some(&2));
    assert_eq!(report.stage_counts.get("embedding:embed-model"), Some(&1));

    let e2 = log.events.iter().find(|e| e.id == "e2").unwrap();
    let by = e2
        .attributes
        .iter()
        .find(|a| a.name == "substanceBy")
        .unwrap();
    assert_eq!(by.value, AttrValue::String("embedding:embed-model".into()));
    let label = e2
        .attributes
        .iter()
        .find(|a| a.name == "substance")
        .unwrap();
    assert_eq!(label.value, AttrValue::String("substantive".into()));
}

#[test]
fn ambiguous_rule_matches_fall_through() {
    let mut task = rules_task(r#"["rules"]"#);
    // "thanks!" now matches both labels' patterns → ambiguous → unlabeled
    task.patterns
        .insert("substantive".into(), vec!["(?i)thanks".into()]);
    let client = ChatClient::new(&NeverCalled, "http://fake/v1", "unused-model");
    let mut cache = Cache::default();
    let (_, report) = annotate(&task, &client, &mut cache, sample(), 64, |_, _| {}).unwrap();
    assert_eq!(report.labeled, 0);
    assert_eq!(report.unlabeled, 3);
}

#[test]
fn changing_examples_invalidates_the_cache() {
    let client = ChatClient::new(&FakeEmbedder, "http://fake/v1", "embed-model");
    let mut cache = Cache::default();
    annotate(
        &embedding_task(),
        &client,
        &mut cache,
        sample(),
        64,
        |_, _| {},
    )
    .unwrap();
    let entries_before = cache.labels.len();

    let mut task = embedding_task();
    task.examples
        .get_mut("substantive")
        .unwrap()
        .push("thanks for thinking about this, but the flag is broken".to_owned());
    annotate(&task, &client, &mut cache, sample(), 64, |_, _| {}).unwrap();
    // new context → new keys; the old entries stay but are not reused
    assert!(cache.labels.len() > entries_before);
}
