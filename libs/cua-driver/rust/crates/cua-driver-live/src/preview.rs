// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Cua AI, Inc.

//! An MCP viewer can follow the app even during an action program. This is
//! a latest-value channel, never a queue. Reads cannot open a stream, renew
//! a lease, mint a view, or choose a target. Only SDK display-only images
//! can be published here.

use cua_driver_core::protocol::{Request, Response};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::sync::Arc;
use tokio::{sync::watch, time::Instant};

pub(super) const URI: &str = "cua://live/preview";
pub(super) const SUBSCRIPTION_ID_KEY: &str = "io.modelcontextprotocol/subscriptionId";

fn subscription_key(id: &Value) -> String {
    serde_json::to_string(id).unwrap_or_default()
}

/// An immutable frame. Its sequence is local to this stream and grants no
/// authority to act.
#[derive(Clone)]
pub struct Frame {
    pub window: u64,
    pub sequence: u64,
    pub repaints: u64,
    pub at: std::time::Instant,
    pub payload: Arc<Value>,
}

#[derive(Clone, Copy, Default)]
pub(super) struct Demand {
    pub subscribed: bool,
    pub desktop: bool,
    pub polls: u64,
    pub actor: Option<Instant>,
}

/// The watch carries ids from the authorized display-only observation,
/// never titles, arbitrary SDK fields, pixels or another app's focus id.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct Snapshot {
    pub focus: Option<u64>,
    pub modals: Vec<u64>,
    pub popups: Vec<u64>,
    pub blocked: bool,
}

impl Snapshot {
    fn from_reply(pid: u32, window: u64, data: &Value, focus: Option<u64>) -> Self {
        let mut state = Self {
            focus: focus.filter(|id| *id == window),
            blocked: super::modal_blocks(window, data),
            ..Self::default()
        };
        let children = |key: &str| data[key].as_array().into_iter().flatten();
        for item in
            children("dialogs").filter(|w| w["transient_for"] == window && w["modal"] == true)
        {
            if item.get("owning_pid").is_none_or(|owner| *owner == pid) {
                state.modals.extend(item["window_id"].as_u64());
            }
        }
        for item in children("popups").filter(|w| w["pid"] == pid) {
            state.popups.extend(item["window_id"].as_u64());
        }
        for item in children("owned_windows") {
            let Some(id) = item["window_id"].as_u64() else {
                continue;
            };
            if !super::os::owned_by(pid, id) {
                continue;
            }
            if data["window_enabled"] == false {
                state.modals.push(id);
            } else {
                state.popups.push(id);
            }
        }
        state.modals.sort_unstable();
        state.popups.sort_unstable();
        state
    }
}

#[derive(Clone)]
pub struct Publisher {
    pub(super) state: watch::Sender<Option<Snapshot>>,
    pub latest: watch::Sender<Option<Frame>>,
    pub demand: watch::Sender<Demand>,
}

impl Publisher {
    /// Piggyback on an existing camera read. No extra capture or lease.
    pub(super) async fn observe(&self, driver: &super::Driver, window: u64, data: &Value) {
        let pid = driver.target.pid;
        if !self.demand.borrow().desktop || data["pid"] != pid || data["window_id"] != window {
            return;
        }
        let focus = tokio::task::spawn_blocking(move || super::os::focus(pid, window))
            .await
            .ok()
            .flatten();
        if driver.target.verify().is_err() || !self.demand.borrow().desktop {
            return;
        }
        let next = Snapshot::from_reply(pid, window, data, focus);
        self.state.send_if_modified(|state| {
            if state.as_ref() == Some(&next) {
                return false;
            }
            *state = Some(next);
            true
        });
    }
}

pub(super) enum Update {
    Preview(Option<Frame>),
    State(Option<Snapshot>),
}

pub struct Viewer {
    state: watch::Receiver<Option<Snapshot>>,
    pub(super) native: bool,
    #[cfg(feature = "experimental-realtime")]
    pub(super) push: bool,
    latest: watch::Receiver<Option<Frame>>,
    demand: watch::Sender<Demand>,
    legacy_subscribed: bool,
    listen_subscriptions: BTreeMap<String, bool>,
}

/// The preview's entry in `resources/list`.
pub fn resource() -> Value {
    json!({
        "uri": URI, "name":"Live window preview",
        "description":"Latest display-only image. Never use for input. A computer view starts capture."
    })
}

pub fn channel() -> (Publisher, Viewer) {
    let (frames, latest) = watch::channel(None);
    let (snapshots, state) = watch::channel(None);
    let demand = watch::Sender::new(Demand::default());
    (
        Publisher {
            state: snapshots,
            latest: frames,
            demand: demand.clone(),
        },
        Viewer {
            native: false,
            state,
            latest,
            demand,
            legacy_subscribed: false,
            listen_subscriptions: BTreeMap::new(),
            #[cfg(feature = "experimental-realtime")]
            push: false,
        },
    )
}

impl Viewer {
    fn has_listen_preview(&self) -> bool {
        self.listen_subscriptions.values().any(|wants| *wants)
    }

    fn sync_demand(&self) {
        let want = self.legacy_subscribed || self.has_listen_preview();
        self.demand.send_if_modified(|d| {
            let next = want || d.desktop;
            if d.subscribed == next {
                return false;
            }
            d.subscribed = next;
            true
        });
    }

    pub fn streaming(&self) -> bool {
        #[cfg(feature = "experimental-realtime")]
        if self.push {
            return true;
        }
        self.demand.borrow().desktop
    }

    /// Only consume snapshots during a native watch. Push, subscribe
    /// and unwatch share the same demand, including during a turn.
    pub(super) async fn notification(&mut self) -> Update {
        let demand = *self.demand.borrow();
        tokio::select! {
            Ok(()) = self.state.changed(), if demand.desktop =>
                Update::State(self.state.borrow_and_update().clone()),
            Ok(()) = self.latest.changed(), if demand.subscribed =>
                Update::Preview(self.streaming().then(|| self.latest.borrow_and_update().clone()).flatten()),
            else => std::future::pending().await,
        }
    }

    /// Handle preview resource and MCP `2026-07-28` subscription RPCs,
    /// returning an optional follow-up notification (such as
    /// `notifications/subscriptions/acknowledged`) to emit before the reply.
    pub fn request_with_notice(&mut self, req: &Request, id: Value) -> (Response, Option<Value>) {
        match req.method.as_str() {
            "subscriptions/listen" => self.handle_subscriptions_listen(req, id),
            "subscriptions/cancel" => (self.handle_subscriptions_cancel(req, id), None),
            _ => (self.request(req, id), None),
        }
    }

    fn handle_subscriptions_listen(&mut self, req: &Request, id: Value) -> (Response, Option<Value>) {
        let Some(params) = req.params.as_ref().and_then(Value::as_object) else {
            return (
                Response::error(id, -32602, "subscriptions/listen requires a params object"),
                None,
            );
        };
        let Some(raw_notifications) = params.get("notifications") else {
            return (
                Response::error(id, -32602, "subscriptions/listen requires params.notifications"),
                None,
            );
        };

        let mut wants_preview = false;
        let acked = match raw_notifications {
            Value::Array(items) => {
                if let Some(uri) = params.get("uri").and_then(Value::as_str) {
                    if uri != URI {
                        return (Response::error(id, -32002, "Unknown live resource"), None);
                    }
                }
                let mut accepted = Vec::new();
                for item in items {
                    let Some(name) = item.as_str() else {
                        return (
                            Response::error(
                                id,
                                -32602,
                                "subscriptions/listen notifications array must contain strings",
                            ),
                            None,
                        );
                    };
                    match name {
                        "notifications/resources/updated" => {
                            wants_preview = true;
                            accepted.push(json!(name));
                        }
                        "notifications/cua/interrupt"
                        | "notifications/resources/list_changed"
                        | "notifications/tools/list_changed" => {
                            accepted.push(json!(name));
                        }
                        _ => {}
                    }
                }
                Value::Array(accepted)
            }
            Value::Object(filter) => {
                let mut accepted = serde_json::Map::new();
                if let Some(raw_uris) = filter.get("resourceSubscriptions") {
                    let Some(uris) = raw_uris.as_array() else {
                        return (
                            Response::error(
                                id,
                                -32602,
                                "resourceSubscriptions must be an array of URIs",
                            ),
                            None,
                        );
                    };
                    let mut accepted_uris = Vec::new();
                    for uri in uris {
                        let Some(uri_str) = uri.as_str() else {
                            return (
                                Response::error(
                                    id,
                                    -32602,
                                    "resourceSubscriptions entries must be strings",
                                ),
                                None,
                            );
                        };
                        if uri_str != URI {
                            return (Response::error(id, -32002, "Unknown live resource"), None);
                        }
                        wants_preview = true;
                        accepted_uris.push(json!(uri_str));
                    }
                    accepted.insert("resourceSubscriptions".into(), Value::Array(accepted_uris));
                }
                if filter.get("resourcesListChanged") == Some(&Value::Bool(true)) {
                    accepted.insert("resourcesListChanged".into(), Value::Bool(true));
                }
                if filter.get("toolsListChanged") == Some(&Value::Bool(true)) {
                    accepted.insert("toolsListChanged".into(), Value::Bool(true));
                }
                Value::Object(accepted)
            }
            _ => {
                return (
                    Response::error(
                        id,
                        -32602,
                        "subscriptions/listen params.notifications must be an array or object",
                    ),
                    None,
                );
            }
        };

        self.listen_subscriptions
            .insert(subscription_key(&id), wants_preview);
        self.sync_demand();
        if wants_preview {
            self.latest.borrow_and_update();
        }
        let notice = json!({
            "jsonrpc": "2.0",
            "method": "notifications/subscriptions/acknowledged",
            "params": {
                "notifications": acked,
                "_meta": {
                    "io.modelcontextprotocol/subscriptionId": id
                }
            }
        });
        let result = json!({
            "io.modelcontextprotocol/subscriptionId": id,
            "_meta": {
                "io.modelcontextprotocol/subscriptionId": id
            }
        });
        (Response::ok(id, result), Some(notice))
    }

    fn handle_subscriptions_cancel(&mut self, req: &Request, id: Value) -> Response {
        let sub_id = req.params.as_ref().and_then(|p| {
            p.get(SUBSCRIPTION_ID_KEY)
                .or_else(|| p.get("subscriptionId"))
                .or_else(|| p.get("id"))
        });
        let Some(sub_id) = sub_id else {
            return Response::error(
                id,
                -32602,
                "subscriptions/cancel requires io.modelcontextprotocol/subscriptionId",
            );
        };
        let removed = self
            .listen_subscriptions
            .remove(&subscription_key(sub_id))
            .is_some();
        self.sync_demand();
        Response::ok(
            id,
            json!({
                "cancelled": removed,
                "io.modelcontextprotocol/subscriptionId": sub_id
            }),
        )
    }

    pub fn request(&mut self, req: &Request, id: Value) -> Response {
        let method = req.method.as_str();
        match method {
            "subscriptions/listen" => return self.handle_subscriptions_listen(req, id).0,
            "subscriptions/cancel" => return self.handle_subscriptions_cancel(req, id),
            "desktop/watch" | "desktop/unwatch" if self.native => {
                let watch = method == "desktop/watch";
                #[cfg(feature = "experimental-realtime")]
                {
                    self.push = false;
                }
                if !watch {
                    self.legacy_subscribed = false;
                }
                let keep_listen = self.has_listen_preview();
                self.demand.send_modify(|d| {
                    d.desktop = watch;
                    d.subscribed = watch || keep_listen;
                });
                self.latest.borrow_and_update();
                self.state.borrow_and_update();
                return Response::ok(id, json!({"watching":watch}));
            }
            "resources/list" => return Response::ok(id, json!({"resources":[resource()]})),
            "resources/templates/list" => return Response::ok(id, json!({"resourceTemplates":[]})),
            "resources/read" | "resources/subscribe" | "resources/unsubscribe" => (),
            _ => return Response::method_not_found(id, method),
        }
        if req.params.as_ref().and_then(|p| p["uri"].as_str()) != Some(URI) {
            return Response::error(id, -32002, "Unknown live resource");
        }
        if method != "resources/read" {
            let wants_push = req
                .params
                .as_ref()
                .is_some_and(|p| p["_meta"]["ai.cua/push"] == true);
            #[cfg(not(feature = "experimental-realtime"))]
            if wants_push {
                return Response::error(
                    id,
                    -32602,
                    "ai.cua/push requires the experimental-realtime feature",
                );
            }
            #[cfg(feature = "experimental-realtime")]
            {
                self.push = method == "resources/subscribe" && wants_push;
            }
            self.legacy_subscribed = method == "resources/subscribe";
            let keep_listen = self.has_listen_preview();
            let want_subscribed = self.legacy_subscribed || keep_listen;
            self.demand.send_if_modified(|d| {
                let before = (d.subscribed, d.desktop);
                d.subscribed = want_subscribed;
                d.desktop = false;
                (d.subscribed, d.desktop) != before
            });
            self.latest.borrow_and_update();
            return Response::ok(id, json!({}));
        }
        // A polling client gets the last frame immediately and requests
        // one refresh on an existing stream. Never extend the actor lease.
        self.demand.send_if_modified(|d| {
            if d.subscribed {
                return false;
            }
            d.polls = d.polls.wrapping_add(1);
            true
        });
        let latest = self.latest.borrow_and_update();
        let Some(frame) = latest.as_ref() else {
            return Response::error(id, -32002, "No active preview");
        };
        Response::ok(
            id,
            json!({"contents":[{
                "uri":URI, "mimeType":frame.payload["mimeType"], "blob":frame.payload["data"],
                "_meta":{"window":frame.window,"sequence":frame.sequence,"repaints":frame.repaints,
                    "age_ms":frame.at.elapsed().as_millis(),"display_only":true}
            }]}),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn foreign_modals_interrupt_without_exposing_foreign_ids() {
        let data = json!({
            "dialogs":[
                {"window_id":8,"modal":true,"transient_for":7},
                {"window_id":91,"modal":true,"transient_for":7,"owning_pid":77},
                {"window_id":92,"modal":true,"transient_for":8}
            ],
            "popups":[{"window_id":4,"pid":42},{"window_id":93,"pid":77}]
        });
        let state = Snapshot::from_reply(42, 7, &data, Some(99));
        assert_eq!(state.focus, None);
        assert_eq!(state.modals, vec![8]);
        assert_eq!(state.popups, vec![4]);
        assert!(state.blocked);
        let foreign = json!({"dialogs":[data["dialogs"][1]]});
        let state = Snapshot::from_reply(42, 7, &foreign, Some(7));
        assert_eq!(state.focus, Some(7));
        assert!(state.modals.is_empty() && state.blocked);
    }

    #[test]
    fn a_watch_cannot_select_a_target_or_renew_the_actor() {
        let (publisher, mut viewer) = channel();
        assert!(rpc(&mut viewer, "desktop/watch", URI)
            .get("error")
            .is_some());
        viewer.native = true;
        assert_eq!(
            rpc(&mut viewer, "desktop/watch", URI)["result"]["watching"],
            true
        );
        assert!(publisher.demand.borrow().desktop);
        assert_eq!(publisher.demand.borrow().actor, None);
        assert!(publisher.latest.borrow().is_none());
        rpc(&mut viewer, "desktop/unwatch", URI);
        assert!(!publisher.demand.borrow().subscribed);
    }

    #[tokio::test]
    async fn pending_state_is_discarded_after_unwatch() {
        let (publisher, mut viewer) = channel();
        viewer.native = true;
        rpc(&mut viewer, "desktop/watch", URI);
        publisher.state.send_replace(Some(Snapshot::default()));
        rpc(&mut viewer, "desktop/unwatch", URI);
        publisher.state.send_replace(Some(Snapshot::default()));
        rpc(&mut viewer, "resources/subscribe", URI);
        publisher.latest.send_replace(None);
        assert!(matches!(viewer.notification().await, Update::Preview(None)));
        assert!(viewer.state.has_changed().unwrap());
    }

    fn rpc(viewer: &mut Viewer, method: &str, uri: &str) -> Value {
        let req: Request = serde_json::from_value(json!({
            "jsonrpc":"2.0", "id":1, "method":method, "params":{"uri":uri}
        }))
        .unwrap();
        json!(viewer.request(&req, json!(1)))
    }

    #[cfg(feature = "experimental-realtime")]
    #[tokio::test]
    async fn push_delivers_display_only_pixels_without_a_view() {
        let (publisher, mut viewer) = channel();
        let req = serde_json::from_value(json!({"jsonrpc":"2.0","id":1,
            "method":"resources/subscribe","params":{"uri":URI,"_meta":{"ai.cua/push":true}}}))
        .unwrap();
        viewer.request(&req, json!(1));
        publisher.latest.send_replace(Some(Frame {
            window: 7,
            sequence: 4,
            repaints: 6,
            at: Instant::now().into_std(),
            payload: Arc::new(json!({"data":"abc"})),
        }));
        let Update::Preview(Some(frame)) = viewer.notification().await else {
            panic!("missing pushed frame")
        };
        assert_eq!((frame.window, frame.sequence), (7, 4));
        assert_eq!(*frame.payload, json!({"data":"abc"}));
        let mut unsubscribe = req;
        unsubscribe.method = "resources/unsubscribe".into();
        viewer.request(&unsubscribe, json!(2));
        assert!(!viewer.push);
    }

    #[cfg(not(feature = "experimental-realtime"))]
    #[test]
    fn push_is_rejected_without_experimental_realtime() {
        let (_publisher, mut viewer) = channel();
        let req = serde_json::from_value(json!({"jsonrpc":"2.0","id":1,
            "method":"resources/subscribe","params":{"uri":URI,"_meta":{"ai.cua/push":true}}}))
        .unwrap();
        let reply = json!(viewer.request(&req, json!(1)));
        assert_eq!(reply["error"]["code"], -32602);
    }

    #[tokio::test]
    async fn a_slow_viewer_receives_only_the_latest_preview_and_no_authority() {
        let (publisher, mut viewer) = channel();
        assert_eq!(
            rpc(&mut viewer, "resources/subscribe", "cua://live/foreign")["error"]["code"],
            -32002
        );
        assert_eq!(
            rpc(&mut viewer, "resources/subscribe", URI)["result"],
            json!({})
        );
        assert!(publisher.demand.borrow().subscribed);
        for n in 1..=100 {
            publisher.latest.send_replace(Some(Frame {
                window: 13,
                sequence: n,
                repaints: n * 2,
                at: Instant::now().into_std(),
                payload: Arc::new(json!({"mimeType":"image/png","data":n.to_string()})),
            }));
        }
        assert!(matches!(viewer.notification().await, Update::Preview(None)));
        let reply = rpc(&mut viewer, "resources/read", URI);
        let image = &reply["result"]["contents"][0];
        assert_eq!(image["blob"], "100");
        assert_eq!(image["_meta"]["display_only"], true);
        assert_eq!(image["_meta"]["sequence"], 100);
        assert_eq!(image["_meta"]["repaints"], 200);
        assert!(image["_meta"].get("view").is_none());
        assert!(!viewer.latest.has_changed().unwrap());
        assert_eq!(publisher.demand.borrow().polls, 0);
        rpc(&mut viewer, "resources/unsubscribe", URI);
        assert!(!publisher.demand.borrow().subscribed);
        publisher.latest.send_replace(None);
        assert_eq!(
            rpc(&mut viewer, "resources/read", URI)["error"]["code"],
            -32002
        );
        assert_eq!(publisher.demand.borrow().polls, 1);
    }
}
