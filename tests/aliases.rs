use chrono::DateTime;
use ocel::{Event, EventType, Object, ObjectType, Ocel, Relationship};
use ocel_annotate::aliases::{propose, propose_with_embeddings, to_recipe};
use ocel_annotate::client::{ClientError, HttpPost};
use ocel_annotate::ChatClient;

/// A log with `user` objects and one event per (user, count) to weight
/// canonical selection.
fn log_with_users(users: &[(&str, usize)]) -> Ocel {
    let mut events = Vec::new();
    for (user, count) in users {
        for n in 0..*count {
            events.push(Event {
                id: format!("{user}-{n}"),
                event_type: "touch".into(),
                time: DateTime::from_timestamp(i64::try_from(n).expect("small"), 0).unwrap(),
                attributes: vec![],
                relationships: vec![Relationship {
                    object_id: (*user).to_owned(),
                    qualifier: "actor".into(),
                }],
            });
        }
    }
    Ocel {
        event_types: vec![EventType {
            name: "touch".into(),
            attributes: vec![],
        }],
        object_types: vec![ObjectType {
            name: "user".into(),
            attributes: vec![],
        }],
        events,
        objects: users
            .iter()
            .map(|(user, _)| Object {
                id: (*user).to_owned(),
                object_type: "user".into(),
                attributes: vec![],
                relationships: vec![],
            })
            .collect(),
    }
}

#[test]
fn bot_variants_group_by_token_key() {
    let log = log_with_users(&[("renovate[bot]", 5), ("bot:renovate", 2), ("alice", 9)]);
    let proposals = propose(&log, "user", 0.99);
    assert_eq!(proposals.proposals.len(), 1);
    let group = &proposals.proposals[0];
    assert!(!group.approved);
    assert_eq!(group.canonical, "renovate[bot]"); // busier id wins
    assert_eq!(group.ids, vec!["bot:renovate", "renovate[bot]"]);
    assert!(group.evidence[0].contains("same tokens"));
}

#[test]
fn similar_names_pair_by_jaro_winkler() {
    let log = log_with_users(&[("alice-smith", 1), ("alicesmith", 3), ("bob", 1)]);
    let proposals = propose(&log, "user", 0.92);
    assert_eq!(proposals.proposals.len(), 1);
    let group = &proposals.proposals[0];
    assert_eq!(group.canonical, "alicesmith");
    assert!(group.evidence.iter().any(|e| e.contains("name similarity")));
}

#[test]
fn unrelated_ids_produce_no_proposals() {
    let log = log_with_users(&[("alice", 1), ("bob", 1), ("carol", 1)]);
    let proposals = propose(&log, "user", 0.92);
    assert!(proposals.proposals.is_empty());
}

#[test]
fn chained_evidence_merges_into_one_group() {
    // a~b by tokens, b~c by name similarity → one group of three
    let log = log_with_users(&[
        ("renovate[bot]", 1),
        ("bot:renovate", 1),
        ("bot-renovatee", 1),
    ]);
    let proposals = propose(&log, "user", 0.9);
    assert_eq!(proposals.proposals.len(), 1);
    assert_eq!(proposals.proposals[0].ids.len(), 3);
}

#[test]
fn only_approved_groups_reach_the_recipe() {
    let log = log_with_users(&[
        ("renovate[bot]", 5),
        ("bot:renovate", 2),
        ("alice-smith", 1),
        ("alicesmith", 3),
    ]);
    let mut proposals = propose(&log, "user", 0.92);
    assert_eq!(proposals.proposals.len(), 2);
    for group in &mut proposals.proposals {
        if group.canonical == "renovate[bot]" {
            group.approved = true;
        }
    }

    let recipe = to_recipe(&proposals, "apply-aliases");
    assert_eq!(recipe["name"], "apply-aliases");
    let aliases = &recipe["steps"][0]["mapObjectIds"]["aliases"];
    assert_eq!(aliases["bot:renovate"], "renovate[bot]");
    // the unapproved pair is absent, and canonicals never appear as keys
    assert!(aliases.get("alice-smith").is_none());
    assert!(aliases.get("renovate[bot]").is_none());
}

/// Embeds `zz-one` and `zz-two` identically, everything else orthogonal.
struct TwinEmbedder;

impl HttpPost for &TwinEmbedder {
    fn post(&self, url: &str, body: &serde_json::Value) -> Result<(u16, String), ClientError> {
        assert!(url.ends_with("/embeddings"), "{url}");
        let inputs = body["input"].as_array().unwrap();
        let data: Vec<serde_json::Value> = inputs
            .iter()
            .enumerate()
            .map(|(index, text)| {
                let vector = if text.as_str().unwrap().starts_with("zz") {
                    [1.0, 0.0]
                } else {
                    [0.0, 1.0]
                };
                serde_json::json!({"index": index, "embedding": vector})
            })
            .collect();
        Ok((200, serde_json::json!({"data": data}).to_string()))
    }
}

#[test]
fn embedding_pairs_add_semantic_candidates() {
    // no shared tokens, low string similarity — only the embedding sees it
    let log = log_with_users(&[("zz-one", 1), ("zz-two", 4), ("alice", 1)]);
    let without = propose(&log, "user", 0.95);
    assert!(without.proposals.is_empty());

    let client = ChatClient::new(&TwinEmbedder, "http://fake/v1", "embed-model");
    let proposals = propose_with_embeddings(&log, "user", 0.95, &client, 0.9).unwrap();
    assert_eq!(proposals.proposals.len(), 1);
    let group = &proposals.proposals[0];
    assert_eq!(group.canonical, "zz-two");
    assert!(group
        .evidence
        .iter()
        .any(|e| e.contains("embedding similarity")));
}
