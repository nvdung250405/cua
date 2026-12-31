// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Cua AI, Inc.

use super::*;
use base64::{engine::general_purpose::STANDARD, Engine};
use cua_driver_core::ipc::lanes::{Receiver, SLOTS};
use image::{codecs::png::PngEncoder, ExtendedColorType, ImageEncoder};
use std::time::Duration;
use tokio::io::BufReader;

fn png() -> String {
    let mut bytes = Vec::new();
    PngEncoder::new(&mut bytes)
        .write_image(&[127; 16 * 16 * 3], 16, 16, ExtendedColorType::Rgb8)
        .unwrap();
    STANDARD.encode(bytes)
}

#[tokio::test]
async fn encoded_frames_keep_their_dimensions_and_exact_bytes_across_sizes() {
    let ring = FrameWriter::new().unwrap();
    let frames = ring.reader().unwrap();
    let (reader, writer) = tokio::io::duplex(1024);
    let out = Output::open_async(writer, Some(ring));
    let mut input = Receiver::new(BufReader::new(reader));
    let mut copy = Vec::new();
    for (width, height) in [(128, 128), (5, 9), (321, 100)] {
        let mut jpeg = vec![];
        image::codecs::jpeg::JpegEncoder::new(&mut jpeg)
            .encode(
                &vec![173; (width * height * 3) as usize],
                width,
                height,
                ExtendedColorType::Rgb8,
            )
            .unwrap();
        out.update(preview::Update::Preview(Some(preview::Frame {
            window: 9,
            sequence: width.into(),
            at: tokio::time::Instant::now().into_std(),
            repaints: 0,
            payload: Arc::new(
                json!({"type":"image","mimeType":"image/jpeg","data":STANDARD.encode(&jpeg)}),
            ),
        })))
        .unwrap();
        let record = tokio::time::timeout(Duration::from_secs(2), input.receive())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        let Event::Frame { frame, .. } = record.message else {
            panic!("expected JPEG")
        };
        assert_eq!((frame.width, frame.height), (width, height));
        assert!(frames.copy_into(frame, &mut copy).unwrap());
        assert_eq!(copy, jpeg);
    }
    out.finish().await.unwrap();
}

#[tokio::test]
async fn only_descriptors_cross_the_socket_and_mcp_round_trips_exactly() {
    let data = png();
    let image = json!({"type":"image","mimeType":"image/png","data":data});
    let resource = json!({"uri":"cua://test","mimeType":"image/png","blob":data});
    let ring = FrameWriter::new().unwrap();
    let frames = ring.reader().unwrap();
    let (reader, writer) = tokio::io::duplex(2048);
    let out = Output::open_async(writer, Some(ring));
    let mut input = Receiver::new(BufReader::new(reader));
    out.epoch(72);
    let mut bytes = Vec::new();
    for (index, result) in [
        json!({"content":[image,{"type":"resource","resource":resource}],"structuredContent":{"data":"text"}}),
        json!({"contents":[resource]}),
    ].into_iter().enumerate() {
        let response = Response::ok(json!(index), result);
        let expected = serde_json::to_value(&response).unwrap();
        out.send(response).unwrap();
        let record = input.receive().await.unwrap().unwrap();
        let wire = serde_json::to_string(&record).unwrap();
        assert!(!wire.contains(&data));
        assert!(wire.contains("\"e\":72"));
        assert_eq!(to_stdio(record.message, Some(&frames), &mut bytes).unwrap(), Some(expected));
    }
    out.update(preview::Update::Preview(Some(preview::Frame {
        window: 7,
        sequence: 8,
        at: tokio::time::Instant::now().into_std(),
        repaints: 2,
        payload: Arc::new(image.clone()),
    })))
    .unwrap();
    let record = input.receive().await.unwrap().unwrap();
    assert_eq!(record.seq, 3);
    assert!(serde_json::to_vec(&record).unwrap().len() < 150);
    assert_eq!(
        to_stdio(record.message, Some(&frames), &mut bytes)
            .unwrap()
            .unwrap(),
        json!({"jsonrpc":"2.0","method":"notifications/cua/frame",
            "params":{"window":7,"sequence":8,"display_only":true,"image":image}})
    );
    out.finish().await.unwrap();
}

#[tokio::test]
async fn stale_or_missing_pixels_never_become_a_different_receipt() {
    let ring = FrameWriter::new().unwrap();
    let frames = ring.reader().unwrap();
    let (reader, writer) = tokio::io::duplex(4096);
    let out = Output::open_async(writer, Some(ring));
    let mut input = Receiver::new(BufReader::new(reader));
    let data = png();
    let mut first = None;
    for i in 0..=SLOTS {
        out.send(Response::ok(
            json!(i),
            json!({"content":[{"type":"image","mimeType":"image/png","data":data}]}),
        ))
        .unwrap();
        let record = input.receive().await.unwrap().unwrap();
        if i == 0 {
            first = Some(record.message);
        } else if i == 1 {
            let reply = to_stdio(record.message, None, &mut vec![])
                .unwrap()
                .unwrap();
            assert_eq!(reply["error"]["code"], -32603);
        }
    }
    let reply = to_stdio(first.unwrap(), Some(&frames), &mut vec![])
        .unwrap()
        .unwrap();
    assert_eq!(reply["id"], 0);
    assert_eq!(reply["error"]["code"], -32603);
    assert!(reply.get("result").is_none());
    for malformed in [
        json!({"type":"image","data":data}),
        json!({"type":"image","mimeType":"image/png","data":"invalid"}),
    ] {
        out.send(Response::ok(json!(21), json!({"content":[malformed]})))
            .unwrap();
        let record = input.receive().await.unwrap().unwrap();
        let Event::Reply(reply) = record.message else {
            panic!("missing failure receipt")
        };
        assert_eq!(reply["error"]["code"], -32603);
        assert!(reply.get("result").is_none());
    }
    out.finish().await.unwrap();
}

#[tokio::test]
async fn a_blocked_writer_cannot_delay_actor_revocation() {
    let sdk = crate::sdk_adapter::host_driver();
    for stop in [true, false] {
        let driver = super::super::Driver {
            sdk: sdk.clone(),
            target: Arc::new(super::super::target::Target::unbound()),
            foreground: false,
            allow_focus: false,
            image: Default::default(),
            transport: None,
            scope: super::super::new_scope(),
            mock_tool: None,
        };
        let (mut live, viewer) = super::super::new_session(driver, true);
        let (tx, rx) = mpsc::channel(8);
        let (read, writer) = tokio::io::duplex(1);
        let out = Output::open_async(writer, Some(FrameWriter::new().unwrap()));
        let interrupt = if stop {
            json!({"jsonrpc":"2.0","method":"stop","id":4})
        } else {
            json!({"jsonrpc":"2.0","method":"notifications/cancelled","params":{"requestId":2}})
        };
        // The actor sees a ping and then an interrupt while the turn owns
        // the only action slot. No platform call needs to run in this test.
        for req in [
            json!({"jsonrpc":"2.0","method":"initialize","id":1}),
            json!({"jsonrpc":"2.0","method":"tools/call","params":{"name":"computer","arguments":{}},"id":2}),
            json!({"jsonrpc":"2.0","method":"ping","id":3}),
            interrupt,
        ] {
            tx.send(serde_json::from_value(req)).await.unwrap();
        }
        // No one drains even the initialize response until after Stop.
        tokio::time::timeout(
            Duration::from_secs(1),
            requests(&mut live, viewer, &out, None, rx),
        )
        .await
        .expect("actor waited for output")
        .unwrap();
        assert!(matches!(live.state, super::super::State::Stopped));
        let mut input = Receiver::new(BufReader::new(read));
        let received = async {
            let mut ids = vec![];
            while let Some(record) = input.receive().await.unwrap() {
                let Event::Reply(value) = record.message else {
                    panic!("unexpected notice")
                };
                if value["id"] == 2 {
                    assert_eq!(value["error"]["code"], -32800);
                }
                ids.push(value["id"].as_u64().unwrap());
            }
            ids
        };
        let (result, ids) = tokio::join!(out.finish(), received);
        result.unwrap();
        assert_eq!(ids, if stop { vec![1, 3, 2, 4] } else { vec![1, 3] });
    }
    sdk.shutdown().await.unwrap();
}

#[tokio::test]
async fn state_and_interruption_share_the_receipt_sequence() {
    let (read, writer) = tokio::io::duplex(1024);
    let out = Output::open_async(writer, Some(FrameWriter::new().unwrap()));
    out.epoch(31);
    out.snapshot(Some(preview::Snapshot {
        focus: Some(11),
        modals: vec![14],
        popups: vec![22],
        blocked: true,
    }))
    .unwrap();
    out.send(Response::ok(json!("ping"), json!({}))).unwrap();
    let mut input = Receiver::new(BufReader::new(read));
    for n in 1..=4 {
        let record = input.receive().await.unwrap().unwrap();
        assert_eq!(record.seq, n);
        match (n, record.message) {
            (
                1,
                Event::Focus {
                    epoch: TargetEpoch(31),
                    window: Some(11),
                },
            ) => {}
            (
                2,
                Event::Windows {
                    epoch: TargetEpoch(31),
                    modals,
                    popups,
                },
            ) => {
                assert_eq!((modals, popups), (vec![14], vec![22]));
            }
            (
                3,
                Event::Interrupted {
                    epoch: TargetEpoch(31),
                    reason,
                },
            ) => assert_eq!(reason, "modal"),
            (4, Event::Reply(r)) => assert_eq!(r["id"], "ping"),
            _ => panic!("watch event out of order"),
        }
    }
    out.finish().await.unwrap();
}

#[tokio::test]
async fn connections_on_one_daemon_do_not_share_live_sessions() {
    let sdk = crate::sdk_adapter::host_driver();
    for label in ["live-actor", "live-lookup", "live-preview"] {
        for transport in ["mcp-first", "mcp-second", "mcp-first"] {
            let driver = super::super::Driver {
                sdk: sdk.clone(),
                target: Arc::new(super::super::target::Target::unbound()),
                foreground: false,
                allow_focus: false,
                image: Default::default(),
                transport: Some(transport.into()),
                scope: super::super::new_scope(),
                mock_tool: None,
            };
            let args = json!({"pid":1, "window_id":1, "session":label, "display_only":true});
            let result = super::super::invoke(&driver, "get_window_state", args)
                .await
                .unwrap();
            // The capture itself fails here. The session must not refuse it.
            let data = super::super::structured(&result).unwrap_or_default();
            assert_ne!(data["status"], "refused", "{label}: {}", result.text);
        }
    }
    sdk.shutdown().await.unwrap();
}

#[test]
fn only_live_labels_get_the_connection_suffix() {
    let scoped = |session: &str| {
        let mut args = json!({ "session": session });
        super::super::scope_label(&mut args, "3f9a12bc", "mcp-first");
        args["session"].clone()
    };
    assert_eq!(scoped("live-actor"), "live-actor-3f9a12bc");
    assert_eq!(scoped("packed-browser"), "packed-browser-3f9a12bc");
    // The transport ID, the unnamed session, stays unchanged.
    assert_eq!(scoped("mcp-first"), "mcp-first");
}

#[tokio::test]
async fn ff2_default_packed_mcp_tool_surface_is_strictly_bounded() {
    let req: Request =
        serde_json::from_value(json!({"jsonrpc":"2.0","method":"tools/list","id":1})).unwrap();
    let (_publisher, mut viewer) = preview::channel();
    let tool_names = |reply: Response| -> Vec<String> {
        let value = serde_json::to_value(&reply).unwrap();
        value["result"]["tools"]
            .as_array()
            .expect("tools array")
            .iter()
            .map(|tool| tool["name"].as_str().expect("tool name").to_owned())
            .collect()
    };

    // Single-PID mode (`cua-driver mcp --pid PID`) exposes only `computer`.
    let single_pid_tools = tools(None, false);
    let (single_pid_reply, single_pid_notice) = answer(
        &req,
        json!(1),
        &mut viewer,
        &single_pid_tools,
        None,
        false,
        mcp_wire::ProtocolEra::Modern,
        None,
    )
    .await;
    assert!(single_pid_notice.is_none());
    assert_eq!(tool_names(single_pid_reply), vec!["computer"]);

    // Default desktop packed mode (`cua-driver mcp`) exposes at most
    // `["apps", "computer", "browser"]` (or `["apps", "computer"]` when
    // browser policy is off), never opt-in overlay/realtime tools.
    let sdk = crate::sdk_adapter::host_driver();
    let mut desktop = Desktop::load(sdk.clone()).await.unwrap();
    let packed_tools = tools(Some(&desktop), false);
    let (packed_reply, packed_notice) = answer(
        &req,
        json!(2),
        &mut viewer,
        &packed_tools,
        Some(&desktop),
        false,
        mcp_wire::ProtocolEra::Modern,
        None,
    )
    .await;
    assert!(packed_notice.is_none());
    let packed_names = tool_names(packed_reply);
    let expected_default = if desktop.browser.is_some() {
        vec!["apps", "computer", "browser"]
    } else {
        vec!["apps", "computer"]
    };
    assert_eq!(packed_names, expected_default);
    assert!(!packed_names.iter().any(|name| name == "overlay"));
    assert!(packed_names
        .iter()
        .all(|name| matches!(name.as_str(), "apps" | "browser" | "computer")));

    // Explicitly verify policy-disabled browser packed surface.
    desktop.browser = None;
    let no_browser_tools = tools(Some(&desktop), false);
    let (no_browser_reply, no_browser_notice) = answer(
        &req,
        json!(3),
        &mut viewer,
        &no_browser_tools,
        Some(&desktop),
        false,
        mcp_wire::ProtocolEra::Modern,
        None,
    )
    .await;
    assert!(no_browser_notice.is_none());
    assert_eq!(tool_names(no_browser_reply), vec!["apps", "computer"]);

    sdk.shutdown().await.unwrap();
}

#[tokio::test]
async fn copilot_profile_exposes_overlay_and_enforces_guide_mode_hard_lock() {
    let sdk = crate::sdk_adapter::host_driver();
    let desktop = Desktop::load(sdk.clone()).await.unwrap();
    let (_publisher, mut viewer) = preview::channel();
    let list_req: Request =
        serde_json::from_value(json!({"jsonrpc":"2.0","method":"tools/list","id":1})).unwrap();

    // Default (`copilot == false`) must NOT expose `overlay`.
    let default_tools = tools(Some(&desktop), false);
    let (default_reply, _) = answer(
        &list_req,
        json!(1),
        &mut viewer,
        &default_tools,
        Some(&desktop),
        false,
        mcp_wire::ProtocolEra::Modern,
        None,
    )
    .await;
    let default_val = serde_json::to_value(&default_reply).unwrap();
    assert!(default_val["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .all(|t| t["name"] != "overlay"));

    // Co-pilot (`copilot == true`) exposes `overlay` with a valid JSON Schema
    // and advertises its takeover hook capability on discovery.
    let copilot_tools = tools(Some(&desktop), true);
    let (copilot_reply, _) = answer(
        &list_req,
        json!(2),
        &mut viewer,
        &copilot_tools,
        Some(&desktop),
        false,
        mcp_wire::ProtocolEra::Modern,
        Some((
            TakeoverHookCapability::EventDriven,
            ActuationProfile::Balanced,
        )),
    )
    .await;
    let copilot_val = serde_json::to_value(&copilot_reply).unwrap();
    let overlay_entry = copilot_val["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == "overlay")
        .expect("copilot tools/list must include overlay");
    let validator = jsonschema::validator_for(&overlay_entry["inputSchema"]).unwrap();
    assert!(validator.is_valid(&json!({"mode":"guide","clear":true})));

    let init_req: Request =
        serde_json::from_value(json!({"jsonrpc":"2.0","method":"initialize","id":3})).unwrap();
    let (init_reply, _) = answer(
        &init_req,
        json!(3),
        &mut viewer,
        &copilot_tools,
        Some(&desktop),
        false,
        mcp_wire::ProtocolEra::Legacy,
        Some((
            TakeoverHookCapability::EventDriven,
            ActuationProfile::Balanced,
        )),
    )
    .await;
    let init_val = serde_json::to_value(&init_reply).unwrap();
    let copilot_exp = &init_val["result"]["capabilities"]["experimental"]["ai.cua/copilot"];
    assert_eq!(copilot_exp["takeover_hook"], "event_driven");
    assert_eq!(copilot_exp["actuation_profile"], "balanced");
    assert_eq!(copilot_exp["tier1_guard"], true);
    assert_eq!(copilot_exp["tier2_mode"], "off");
    assert_eq!(copilot_exp["review_pause"], true);

    // End-to-end Guide-mode hard lock and QAS-6 Wayland fast-profile gate.
    let driver = super::super::Driver {
        sdk: sdk.clone(),
        target: Arc::new(super::super::target::Target::unbound()),
        foreground: false,
        allow_focus: false,
        image: Default::default(),
        transport: None,
        scope: super::super::new_scope(),
        mock_tool: None,
    };
    let (mut live, viewer) = super::super::new_session_with_copilot(driver, true, true);
    live.takeover_capability = TakeoverHookCapability::Unavailable {
        reason: "wayland_no_global_input_hook",
    };
    let (tx, rx) = mpsc::channel(16);
    let (read, writer) = tokio::io::duplex(16 * 1024);
    let out = Output::open_async(writer, Some(FrameWriter::new().unwrap()));

    let actor = async {
        requests_with_takeover(&mut live, viewer, &out, None, rx, None)
            .await
            .unwrap();
        out.finish().await.unwrap();
    };
    let client = async {
        let mut input = Receiver::new(BufReader::new(read));
        let mut replies = Vec::new();
        for req in [
            json!({"jsonrpc":"2.0","method":"initialize","id":1}),
            json!({"jsonrpc":"2.0","method":"tools/call","id":2,"params":{"name":"overlay","arguments":{"mode":"guide"}}}),
            json!({"jsonrpc":"2.0","method":"tools/call","id":3,"params":{"name":"computer","arguments":{"view":1,"actions":[{"click":{"point":[10,10]}}]}}}),
            json!({"jsonrpc":"2.0","method":"tools/call","id":4,"params":{"name":"computer","arguments":{"view":1,"actions":[{"type":{"row":0,"value":"abc"}},{"key":"enter"}]}}}),
            json!({"jsonrpc":"2.0","method":"tools/call","id":5,"params":{"name":"computer","arguments":{"actuation_profile":"fast"}}}),
            json!({"jsonrpc":"2.0","method":"tools/call","id":6,"params":{"name":"overlay","arguments":{"mode":"act"}}}),
            json!({"jsonrpc":"2.0","method":"tools/call","id":7,"params":{"name":"computer","arguments":{"view":1,"actions":[{"key":"enter"}]}}}),
        ] {
            tx.send(serde_json::from_value(req)).await.unwrap();
            let record = input.receive().await.unwrap().expect("expected reply");
            let Event::Reply(val) = record.message else {
                panic!("expected reply message");
            };
            replies.push(val);
        }
        drop(tx);
        assert!(input.receive().await.unwrap().is_none());
        replies
    };
    let (_, replies) =
        tokio::time::timeout(Duration::from_secs(5), async { tokio::join!(actor, client) })
            .await
            .expect("guide-mode test timed out");

    let by_id = |id: u64| -> &Value {
        replies
            .iter()
            .find(|r| r["id"] == id)
            .unwrap_or_else(|| panic!("missing reply id {id}"))
    };

    // id 2: overlay switches to guide mode.
    let guide_on = by_id(2);
    assert_eq!(guide_on["result"]["isError"], false);
    let guide_payload: Value =
        serde_json::from_str(guide_on["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(guide_payload["mode"], "guide");

    // id 3 & 4: OS input actions blocked with `guide_mode_input_blocked`, 0 attempted.
    for (id, requested) in [(3, 1u64), (4, 2u64)] {
        let blocked = by_id(id);
        assert_eq!(blocked["result"]["isError"], true);
        let meta = &blocked["result"]["_meta"]["ai.cua/live"];
        assert_eq!(meta["error"]["code"], "guide_mode_input_blocked");
        assert_eq!(meta["requested"], requested);
        assert_eq!(meta["attempted"], 0);
        assert_eq!(meta["unattempted"], requested);
        assert!(blocked["result"]["content"]
            .to_string()
            .contains("guide_mode_input_blocked"));
    }

    // id 5: QAS-6 Wayland Unavailable refuses `fast` actuation profile.
    let fast_refused = by_id(5);
    assert_eq!(fast_refused["result"]["isError"], true);
    assert_eq!(
        fast_refused["result"]["_meta"]["ai.cua/live"]["error"]["code"],
        "fast_profile_requires_takeover_hook"
    );

    // id 6: overlay switches back to act mode.
    let act_on = by_id(6);
    assert_eq!(act_on["result"]["isError"], false);
    let act_payload: Value =
        serde_json::from_str(act_on["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(act_payload["mode"], "act");

    // id 7: after switching back to `act`, guide_mode_input_blocked no longer fires.
    let after_act = by_id(7);
    assert_ne!(
        after_act["result"]["_meta"]["ai.cua/live"]["error"]["code"],
        "guide_mode_input_blocked"
    );

    sdk.shutdown().await.unwrap();
}

#[tokio::test]
async fn user_takeover_pauses_turn_emits_interrupt_and_keeps_session_alive() {
    let sdk = crate::sdk_adapter::host_driver();
    let driver = super::super::Driver {
        sdk: sdk.clone(),
        target: Arc::new(super::super::target::Target::unbound()),
        foreground: false,
        allow_focus: false,
        image: Default::default(),
        transport: None,
        scope: super::super::new_scope(),
        mock_tool: None,
    };
    let (mut live, viewer) = super::super::new_session_with_copilot(driver, true, true);
    live.takeover_capability = TakeoverHookCapability::EventDriven;

    let (tx, rx) = mpsc::channel(16);
    let (human_tx, human_rx) = mpsc::channel(16);
    let takeover = TakeoverRuntime::for_test(TakeoverArbiter::with_defaults(), human_rx);
    let (read, writer) = tokio::io::duplex(16 * 1024);
    let out = Output::open_async(writer, Some(FrameWriter::new().unwrap()));

    let actor = async {
        requests_with_takeover(&mut live, viewer, &out, None, rx, Some(takeover))
            .await
            .unwrap();
        out.finish().await.unwrap();
    };

    let client = async {
        let mut input = Receiver::new(BufReader::new(read));

        // 1. Initialize session.
        tx.send(serde_json::from_value(
            json!({"jsonrpc":"2.0","method":"initialize","id":1}),
        ))
        .await
        .unwrap();
        let init = input.receive().await.unwrap().unwrap();
        assert!(matches!(init.message, Event::Reply(v) if v["id"] == 1));

        // 2. Inject real human pointer move (>= 8 px threshold) for the next turn.
        let t0 = monotonic_now_us();
        human_tx
            .send(HumanInputEvent::PointerMove {
                x: 100.0,
                y: 100.0,
                monotonic_us: t0,
            })
            .await
            .unwrap();
        human_tx
            .send(HumanInputEvent::PointerMove {
                x: 112.0,
                y: 100.0,
                monotonic_us: t0,
            })
            .await
            .unwrap();

        // Start a multi-action computer turn; takeover must interrupt before actions run.
        tx.send(serde_json::from_value(json!({
            "jsonrpc":"2.0",
            "method":"tools/call",
            "id":2,
            "params":{
                "name":"computer",
                "arguments":{"view":1,"actions":[{"key":"tab"},{"key":"enter"}]}
            }
        })))
        .await
        .unwrap();

        let interrupt_rec = input.receive().await.unwrap().unwrap();
        let Event::Notice(notice) = interrupt_rec.message else {
            panic!("expected notifications/cua/interrupt notice before reply");
        };
        assert_eq!(notice["method"], "notifications/cua/interrupt");
        assert_eq!(notice["params"]["reason"], "user_takeover");
        assert_eq!(notice["params"]["trigger"], "pointer_move");
        assert_eq!(notice["params"]["session_state"], "paused_by_user");
        assert_eq!(notice["params"]["unattempted_actions"], 2);

        let turn_rec = input.receive().await.unwrap().unwrap();
        let Event::Reply(turn_reply) = turn_rec.message else {
            panic!("expected partial receipt reply for interrupted turn");
        };
        assert_eq!(turn_reply["id"], 2);
        assert_eq!(turn_reply["result"]["isError"], true);
        let meta = &turn_reply["result"]["_meta"]["ai.cua/live"];
        assert_eq!(meta["error"]["code"], "user_takeover");
        assert_eq!(meta["unattempted"], 2);
        let outcome = &meta["timeline"]["outcome"];
        assert_eq!(outcome["user_takeover_triggered"], true);
        assert!(outcome["takeover_latency_us"].is_u64());

        // 3. Session must remain open and accept follow-up live-steering calls.
        tx.send(serde_json::from_value(
            json!({"jsonrpc":"2.0","method":"ping","id":3}),
        ))
        .await
        .unwrap();
        let ping_rec = input.receive().await.unwrap().unwrap();
        assert!(matches!(ping_rec.message, Event::Reply(v) if v["id"] == 3));

        tx.send(serde_json::from_value(json!({
            "jsonrpc":"2.0",
            "method":"tools/call",
            "id":4,
            "params":{"name":"overlay","arguments":{"mode":"guide"}}
        })))
        .await
        .unwrap();
        let steer_rec = input.receive().await.unwrap().unwrap();
        let Event::Reply(steer_reply) = steer_rec.message else {
            panic!("expected live-steering overlay reply");
        };
        assert_eq!(steer_reply["id"], 4);
        assert_eq!(steer_reply["result"]["isError"], false);
        let overlay_out: Value =
            serde_json::from_str(steer_reply["result"]["content"][0]["text"].as_str().unwrap())
                .unwrap();
        assert_eq!(overlay_out["mode"], "guide");

        drop(tx);
        drop(human_tx);
        assert!(input.receive().await.unwrap().is_none());
    };

    tokio::time::timeout(Duration::from_secs(5), async { tokio::join!(actor, client) })
        .await
        .expect("user_takeover test timed out");
    assert!(!matches!(live.state, super::super::State::Stopped));
    sdk.shutdown().await.unwrap();
}

#[tokio::test]
async fn subscriptions_listen_2026_07_28_and_legacy_resources_subscribe_coexist() {
    let (publisher, mut viewer) = preview::channel();
    let tools_val = tools(None, true);

    // 1. Legacy 2025-06-18 `resources/subscribe` works and sets demand.subscribed.
    let legacy_sub: Request = serde_json::from_value(json!({
        "jsonrpc":"2.0","id":1,"method":"resources/subscribe","params":{"uri":preview::URI}
    }))
    .unwrap();
    let (reply, notice) = answer(
        &legacy_sub,
        json!(1),
        &mut viewer,
        &tools_val,
        None,
        false,
        mcp_wire::ProtocolEra::Legacy,
        None,
    )
    .await;
    assert!(notice.is_none());
    assert_eq!(serde_json::to_value(&reply).unwrap()["result"], json!({}));
    assert!(publisher.demand.borrow().subscribed);

    // 2. Modern 2026-07-28 `subscriptions/listen` (array form) emits acknowledged
    //    notification with subscriptionId and coexists with legacy subscription.
    let modern_array_sub: Request = serde_json::from_value(json!({
        "jsonrpc":"2.0",
        "id":"sub-1",
        "method":"subscriptions/listen",
        "params":{
            "notifications":["notifications/resources/updated","notifications/cua/interrupt"]
        }
    }))
    .unwrap();
    let (reply, notice) = answer(
        &modern_array_sub,
        json!("sub-1"),
        &mut viewer,
        &tools_val,
        None,
        false,
        mcp_wire::ProtocolEra::Modern,
        Some((
            TakeoverHookCapability::EventDriven,
            ActuationProfile::Balanced,
        )),
    )
    .await;
    let ack = notice.expect("subscriptions/listen must emit acknowledged notice");
    assert_eq!(ack["method"], "notifications/subscriptions/acknowledged");
    assert_eq!(
        ack["params"]["_meta"]["io.modelcontextprotocol/subscriptionId"],
        "sub-1"
    );
    assert_eq!(
        ack["params"]["notifications"],
        json!(["notifications/resources/updated", "notifications/cua/interrupt"])
    );
    let reply_val = serde_json::to_value(&reply).unwrap();
    assert_eq!(
        reply_val["result"]["io.modelcontextprotocol/subscriptionId"],
        "sub-1"
    );

    // 3. Modern 2026-07-28 `subscriptions/listen` (SubscriptionFilter object form).
    let modern_filter_sub: Request = serde_json::from_value(json!({
        "jsonrpc":"2.0",
        "id":"sub-2",
        "method":"subscriptions/listen",
        "params":{
            "notifications":{"resourceSubscriptions":[preview::URI]}
        }
    }))
    .unwrap();
    let (_reply2, notice2) = answer(
        &modern_filter_sub,
        json!("sub-2"),
        &mut viewer,
        &tools_val,
        None,
        false,
        mcp_wire::ProtocolEra::Modern,
        Some((
            TakeoverHookCapability::EventDriven,
            ActuationProfile::Balanced,
        )),
    )
    .await;
    let ack2 = notice2.expect("filter subscriptions/listen must emit acknowledged notice");
    assert_eq!(
        ack2["params"]["notifications"]["resourceSubscriptions"],
        json!([preview::URI])
    );

    // 4. Legacy `resources/unsubscribe` must NOT drop preview demand while modern
    //    `subscriptions/listen` subscriptions remain active.
    let legacy_unsub: Request = serde_json::from_value(json!({
        "jsonrpc":"2.0","id":2,"method":"resources/unsubscribe","params":{"uri":preview::URI}
    }))
    .unwrap();
    let (_unsub_reply, _) = answer(
        &legacy_unsub,
        json!(2),
        &mut viewer,
        &tools_val,
        None,
        false,
        mcp_wire::ProtocolEra::Legacy,
        None,
    )
    .await;
    assert!(publisher.demand.borrow().subscribed);

    // 5. Cancelling both modern subscriptions drops preview demand cleanly.
    for (req_id, sub_id, still_subscribed) in [(3, "sub-1", true), (4, "sub-2", false)] {
        let cancel: Request = serde_json::from_value(json!({
            "jsonrpc":"2.0",
            "id":req_id,
            "method":"subscriptions/cancel",
            "params":{"io.modelcontextprotocol/subscriptionId":sub_id}
        }))
        .unwrap();
        let (cancel_reply, cancel_notice) = answer(
            &cancel,
            json!(req_id),
            &mut viewer,
            &tools_val,
            None,
            false,
            mcp_wire::ProtocolEra::Modern,
            None,
        )
        .await;
        assert!(cancel_notice.is_none());
        assert_eq!(
            serde_json::to_value(&cancel_reply).unwrap()["result"]["cancelled"],
            true
        );
        assert_eq!(publisher.demand.borrow().subscribed, still_subscribed);
    }
}

fn test_review_hud_geometry() -> ReviewHudGeometry {
    ReviewHudGeometry {
        hud: HudBounds {
            x: 200.0,
            y: 100.0,
            width: 360.0,
            height: 140.0,
        },
        confirm_button: HudBounds {
            x: 220.0,
            y: 186.0,
            width: 100.0,
            height: 36.0,
        },
        reject_button: HudBounds {
            x: 340.0,
            y: 186.0,
            width: 100.0,
            height: 36.0,
        },
    }
}

fn make_review_mock_tool(
    pid: u32,
    window_id: u64,
    button_label: &'static str,
    dispatch_count: Arc<std::sync::atomic::AtomicUsize>,
) -> super::super::MockToolFn {
    use cua_driver_sdk::{ImageContent, ToolResult};
    use std::sync::atomic::Ordering;

    let frame_png = png();
    Arc::new(move |name: &str, _args: Value| match name {
        "list_windows" => {
            let data = json!({
                "windows": [{
                    "pid": pid,
                    "window_id": window_id,
                    "app_name": "Notes",
                    "title": "Workspace",
                    "bounds": {"x": 0.0, "y": 0.0, "width": 800.0, "height": 600.0},
                    "z_index": 1,
                    "is_on_screen": true
                }]
            });
            ToolResult {
                text: "ok".into(),
                images: Vec::new(),
                structured_json: Some(data.to_string()),
                is_error: false,
                error_code: None,
                action: None,
                degraded: false,
                raw_json: String::new(),
            }
        }
        "get_window_state" => {
            let data = json!({
                "pid": pid,
                "window_id": window_id,
                "app_name": "Notes",
                "snapshot_id": "s00000001",
                "screenshot_frame_valid": true,
                "screenshot_width": 16,
                "screenshot_height": 16,
                "window_bounds": {"x": 0.0, "y": 0.0, "width": 800.0, "height": 600.0},
                "tree_markdown": format!("[0] button \"{button_label}\""),
                "elements": [{
                    "element_index": 0,
                    "element_token": "s00000001:0",
                    "role": "button",
                    "automation_id": "btn-primary",
                    "label": button_label,
                    "frame": {"x": 120.0, "y": 140.0, "w": 96.0, "h": 32.0}
                }]
            });
            ToolResult {
                text: "ok".into(),
                images: vec![ImageContent {
                    mime_type: "image/png".into(),
                    data_base64: frame_png.clone(),
                }],
                structured_json: Some(data.to_string()),
                is_error: false,
                error_code: None,
                action: None,
                degraded: false,
                raw_json: String::new(),
            }
        }
        "run_steps" | "invoke_menu" => {
            dispatch_count.fetch_add(1, Ordering::SeqCst);
            let data = json!({"ok": true, "steps": [{"tool": "click", "ok": true}]});
            ToolResult {
                text: "ok".into(),
                images: Vec::new(),
                structured_json: Some(data.to_string()),
                is_error: false,
                error_code: None,
                action: None,
                degraded: false,
                raw_json: String::new(),
            }
        }
        other => ToolResult {
            text: format!("unexpected mock tool: {other}"),
            images: Vec::new(),
            structured_json: None,
            is_error: true,
            error_code: Some("unexpected_tool".into()),
            action: None,
            degraded: false,
            raw_json: String::new(),
        },
    })
}

#[tokio::test]
async fn ff6a_irreversible_click_pauses_and_dispatches_only_after_hud_confirm() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let pid = if std::process::id() == 4242 { 4243 } else { 4242 };
    let dispatch_count = Arc::new(AtomicUsize::new(0));
    let sdk = crate::sdk_adapter::host_driver();
    let driver = super::super::Driver {
        sdk: sdk.clone(),
        target: Arc::new(super::super::target::Target::for_test(pid)),
        foreground: false,
        allow_focus: false,
        image: Default::default(),
        transport: None,
        scope: super::super::new_scope(),
        mock_tool: Some(make_review_mock_tool(
            pid,
            9,
            "Delete",
            dispatch_count.clone(),
        )),
    };
    let (mut live, viewer) = super::super::new_session_with_copilot(driver, true, true);
    live.takeover_capability = TakeoverHookCapability::EventDriven;

    let geometry = test_review_hud_geometry();
    let (tx, rx) = mpsc::channel(16);
    let (human_tx, human_rx) = mpsc::channel(16);
    let takeover = TakeoverRuntime::for_test_with_review_geometry(
        TakeoverArbiter::with_defaults(),
        human_rx,
        geometry,
    );
    let (read, writer) = tokio::io::duplex(32 * 1024);
    let out = Output::open_async(writer, Some(FrameWriter::new().unwrap()));

    let actor = async {
        requests_with_takeover(&mut live, viewer, &out, None, rx, Some(takeover))
            .await
            .unwrap();
        out.finish().await.unwrap();
    };
    let client = async {
        let mut input = Receiver::new(BufReader::new(read));

        // 1. Initialize and observe initial view (view 1).
        tx.send(serde_json::from_value(
            json!({"jsonrpc":"2.0","method":"initialize","id":1}),
        ))
        .await
        .unwrap();
        let init = input.receive().await.unwrap().unwrap();
        assert!(matches!(init.message, Event::Reply(v) if v["id"] == 1));

        tx.send(serde_json::from_value(json!({
            "jsonrpc":"2.0","method":"tools/call","id":2,
            "params":{"name":"computer","arguments":{}}
        })))
        .await
        .unwrap();
        let obs = input.receive().await.unwrap().unwrap();
        let Event::Reply(obs_reply) = obs.message else {
            panic!("expected observe reply");
        };
        assert_eq!(obs_reply["result"]["isError"], false);
        assert_eq!(obs_reply["result"]["_meta"]["ai.cua/live"]["view"], 1);

        // 2. Click row 0 ("Delete") -> must pause at ReviewPause before any dispatch.
        tx.send(serde_json::from_value(json!({
            "jsonrpc":"2.0","method":"tools/call","id":3,
            "params":{"name":"computer","arguments":{"view":1,"actions":[{"click":{"row":0}}]}}
        })))
        .await
        .unwrap();

        let review_rec = input.receive().await.unwrap().unwrap();
        let Event::Notice(notice) = review_rec.message else {
            panic!("expected notifications/cua/review_required notice");
        };
        assert_eq!(notice["method"], "notifications/cua/review_required");
        assert_eq!(notice["params"]["action_kind"], "click");
        assert_eq!(notice["params"]["risk_tier"], "irreversible_write");
        assert_eq!(notice["params"]["reason_code"], "irreversible_label");
        assert_eq!(dispatch_count.load(Ordering::SeqCst), 0);

        // 3. Move pointer inside HUD (> 8 px) then click Confirm button -> 0 user_takeover.
        let now = monotonic_now_us();
        human_tx
            .send(HumanInputEvent::PointerMove {
                x: 210.0,
                y: 120.0,
                monotonic_us: now,
            })
            .await
            .unwrap();
        human_tx
            .send(HumanInputEvent::PointerMove {
                x: 260.0,
                y: 200.0,
                monotonic_us: now + 500,
            })
            .await
            .unwrap();
        human_tx
            .send(HumanInputEvent::PointerButton {
                x: 260.0,
                y: 200.0,
                monotonic_us: now + 1_000,
            })
            .await
            .unwrap();

        // Next record MUST be the turn reply directly (no `notifications/cua/interrupt`).
        let turn_rec = input.receive().await.unwrap().unwrap();
        let Event::Reply(turn_reply) = turn_rec.message else {
            panic!("expected Reply after ConfirmClick, got unexpected notice");
        };
        assert_eq!(turn_reply["id"], 3);
        assert_eq!(turn_reply["result"]["isError"], false);
        assert_eq!(dispatch_count.load(Ordering::SeqCst), 1);

        let timeline = &turn_reply["result"]["_meta"]["ai.cua/live"]["timeline"];
        let marks = &timeline["marks_us"];
        let t4 = marks["policy_checked_us"].as_i64().expect("t4 present");
        let t5 = marks["review_resolved_us"].as_i64().expect("t5 present");
        let t6 = marks["os_dispatched_us"].as_i64().expect("t6 present");
        assert!(t4 >= 0);
        assert!(t5 >= t4);
        assert!(t6 >= t5);

        let outcome = &timeline["outcome"];
        assert_eq!(outcome["risk_tier"], "irreversible_write");
        assert_eq!(outcome["guard_tier_invoked"], "tier1");
        assert_eq!(outcome["guard_verdict"], "review_confirmed");
        assert_eq!(outcome["user_takeover_triggered"], false);

        drop(tx);
        drop(human_tx);
        assert!(input.receive().await.unwrap().is_none());
    };

    tokio::time::timeout(Duration::from_secs(5), async { tokio::join!(actor, client) })
        .await
        .expect("ff6a confirm test timed out");
    sdk.shutdown().await.unwrap();
}

#[tokio::test]
async fn ff6a_review_pause_rejects_on_reject_button_timeout_and_external_takeover() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let pid = if std::process::id() == 4242 { 4243 } else { 4242 };
    let dispatch_count = Arc::new(AtomicUsize::new(0));
    let sdk = crate::sdk_adapter::host_driver();
    let driver = super::super::Driver {
        sdk: sdk.clone(),
        target: Arc::new(super::super::target::Target::for_test(pid)),
        foreground: false,
        allow_focus: false,
        image: Default::default(),
        transport: None,
        scope: super::super::new_scope(),
        mock_tool: Some(make_review_mock_tool(
            pid,
            9,
            "Delete",
            dispatch_count.clone(),
        )),
    };
    let (mut live, viewer) = super::super::new_session_with_copilot(driver, true, true);
    live.takeover_capability = TakeoverHookCapability::EventDriven;
    live.review_timeout_override = Some(Duration::from_millis(120));

    let geometry = test_review_hud_geometry();
    let (tx, rx) = mpsc::channel(16);
    let (human_tx, human_rx) = mpsc::channel(16);
    let takeover = TakeoverRuntime::for_test_with_review_geometry(
        TakeoverArbiter::with_defaults(),
        human_rx,
        geometry,
    );
    let (read, writer) = tokio::io::duplex(32 * 1024);
    let out = Output::open_async(writer, Some(FrameWriter::new().unwrap()));

    let actor = async {
        requests_with_takeover(&mut live, viewer, &out, None, rx, Some(takeover))
            .await
            .unwrap();
        out.finish().await.unwrap();
    };
    let client = async {
        let mut input = Receiver::new(BufReader::new(read));

        tx.send(serde_json::from_value(
            json!({"jsonrpc":"2.0","method":"initialize","id":1}),
        ))
        .await
        .unwrap();
        assert!(matches!(
            input.receive().await.unwrap().unwrap().message,
            Event::Reply(v) if v["id"] == 1
        ));

        tx.send(serde_json::from_value(json!({
            "jsonrpc":"2.0","method":"tools/call","id":2,
            "params":{"name":"computer","arguments":{}}
        })))
        .await
        .unwrap();
        let Event::Reply(obs) = input.receive().await.unwrap().unwrap().message else {
            panic!("expected initial observe reply");
        };
        assert_eq!(obs["result"]["_meta"]["ai.cua/live"]["view"], 1);

        // (a) Reject button inside ReviewPause HUD -> review_rejected, 0 dispatches.
        tx.send(serde_json::from_value(json!({
            "jsonrpc":"2.0","method":"tools/call","id":3,
            "params":{"name":"computer","arguments":{"view":1,"actions":[{"click":{"row":0}}]}}
        })))
        .await
        .unwrap();
        let Event::Notice(rev_a) = input.receive().await.unwrap().unwrap().message else {
            panic!("expected review_required for case (a)");
        };
        assert_eq!(rev_a["method"], "notifications/cua/review_required");
        human_tx
            .send(HumanInputEvent::PointerButton {
                x: 380.0,
                y: 200.0,
                monotonic_us: monotonic_now_us(),
            })
            .await
            .unwrap();
        let Event::Reply(reply_a) = input.receive().await.unwrap().unwrap().message else {
            panic!("expected reply for case (a)");
        };
        assert_eq!(reply_a["id"], 3);
        assert_eq!(reply_a["result"]["isError"], true);
        let meta_a = &reply_a["result"]["_meta"]["ai.cua/live"];
        assert_eq!(meta_a["error"]["code"], "review_rejected");
        assert_eq!(meta_a["timeline"]["outcome"]["guard_verdict"], "review_rejected");
        assert!(meta_a["timeline"]["marks_us"]["os_dispatched_us"].is_null());
        assert_eq!(dispatch_count.load(Ordering::SeqCst), 0);

        // (b) Timeout fail-closed -> review_timeout, 0 dispatches.
        tx.send(serde_json::from_value(json!({
            "jsonrpc":"2.0","method":"tools/call","id":4,
            "params":{"name":"computer","arguments":{"view":2,"actions":[{"click":{"row":0}}]}}
        })))
        .await
        .unwrap();
        let Event::Notice(rev_b) = input.receive().await.unwrap().unwrap().message else {
            panic!("expected review_required for case (b)");
        };
        assert_eq!(rev_b["method"], "notifications/cua/review_required");
        let Event::Reply(reply_b) = input.receive().await.unwrap().unwrap().message else {
            panic!("expected timeout reply for case (b)");
        };
        assert_eq!(reply_b["id"], 4);
        assert_eq!(reply_b["result"]["isError"], true);
        let meta_b = &reply_b["result"]["_meta"]["ai.cua/live"];
        assert_eq!(meta_b["error"]["code"], "review_timeout");
        assert_eq!(meta_b["timeline"]["outcome"]["guard_verdict"], "review_rejected");
        assert!(meta_b["timeline"]["marks_us"]["os_dispatched_us"].is_null());
        assert_eq!(dispatch_count.load(Ordering::SeqCst), 0);

        // (c) External click outside HUD -> interrupt(external_takeover) + review_rejected + session open.
        tx.send(serde_json::from_value(json!({
            "jsonrpc":"2.0","method":"tools/call","id":5,
            "params":{"name":"computer","arguments":{"view":3,"actions":[{"click":{"row":0}}]}}
        })))
        .await
        .unwrap();
        let Event::Notice(rev_c) = input.receive().await.unwrap().unwrap().message else {
            panic!("expected review_required for case (c)");
        };
        assert_eq!(rev_c["method"], "notifications/cua/review_required");
        human_tx
            .send(HumanInputEvent::PointerButton {
                x: 20.0,
                y: 20.0,
                monotonic_us: monotonic_now_us(),
            })
            .await
            .unwrap();
        let Event::Notice(int_c) = input.receive().await.unwrap().unwrap().message else {
            panic!("expected notifications/cua/interrupt for case (c)");
        };
        assert_eq!(int_c["method"], "notifications/cua/interrupt");
        assert_eq!(int_c["params"]["reason"], "external_takeover");
        assert_eq!(int_c["params"]["trigger"], "pointer_button");
        assert_eq!(int_c["params"]["session_state"], "paused_by_user");

        let Event::Reply(reply_c) = input.receive().await.unwrap().unwrap().message else {
            panic!("expected reply for case (c)");
        };
        assert_eq!(reply_c["id"], 5);
        assert_eq!(reply_c["result"]["isError"], true);
        let meta_c = &reply_c["result"]["_meta"]["ai.cua/live"];
        assert_eq!(meta_c["error"]["code"], "external_takeover");
        assert_eq!(meta_c["timeline"]["outcome"]["guard_verdict"], "review_rejected");
        assert_eq!(meta_c["timeline"]["outcome"]["user_takeover_triggered"], true);
        assert!(meta_c["timeline"]["outcome"]["takeover_latency_us"].is_u64());
        assert_eq!(dispatch_count.load(Ordering::SeqCst), 0);

        // Session stays open after ExternalTakeover.
        tx.send(serde_json::from_value(
            json!({"jsonrpc":"2.0","method":"ping","id":6}),
        ))
        .await
        .unwrap();
        assert!(matches!(
            input.receive().await.unwrap().unwrap().message,
            Event::Reply(v) if v["id"] == 6
        ));

        // (d) KillSwitch during ReviewPause -> interrupt(external_takeover, kill_switch) + 0 dispatches.
        tx.send(serde_json::from_value(json!({
            "jsonrpc":"2.0","method":"tools/call","id":7,
            "params":{"name":"computer","arguments":{"view":4,"actions":[{"click":{"row":0}}]}}
        })))
        .await
        .unwrap();
        let Event::Notice(rev_d) = input.receive().await.unwrap().unwrap().message else {
            panic!("expected review_required for case (d)");
        };
        assert_eq!(rev_d["method"], "notifications/cua/review_required");
        human_tx
            .send(HumanInputEvent::KillSwitch {
                monotonic_us: monotonic_now_us(),
            })
            .await
            .unwrap();
        let Event::Notice(int_d) = input.receive().await.unwrap().unwrap().message else {
            panic!("expected notifications/cua/interrupt for case (d)");
        };
        assert_eq!(int_d["method"], "notifications/cua/interrupt");
        assert_eq!(int_d["params"]["reason"], "external_takeover");
        assert_eq!(int_d["params"]["trigger"], "kill_switch");
        assert_eq!(int_d["params"]["session_state"], "paused_by_user");

        let Event::Reply(reply_d) = input.receive().await.unwrap().unwrap().message else {
            panic!("expected reply for case (d)");
        };
        assert_eq!(reply_d["id"], 7);
        assert_eq!(reply_d["result"]["isError"], true);
        let meta_d = &reply_d["result"]["_meta"]["ai.cua/live"];
        assert_eq!(meta_d["error"]["code"], "external_takeover");
        assert_eq!(meta_d["timeline"]["outcome"]["guard_verdict"], "review_rejected");
        assert_eq!(meta_d["timeline"]["outcome"]["user_takeover_triggered"], true);
        assert_eq!(dispatch_count.load(Ordering::SeqCst), 0);

        // Session still alive after KillSwitch.
        tx.send(serde_json::from_value(
            json!({"jsonrpc":"2.0","method":"ping","id":8}),
        ))
        .await
        .unwrap();
        assert!(matches!(
            input.receive().await.unwrap().unwrap().message,
            Event::Reply(v) if v["id"] == 8
        ));

        drop(tx);
        drop(human_tx);
        assert!(input.receive().await.unwrap().is_none());
    };

    tokio::time::timeout(Duration::from_secs(5), async { tokio::join!(actor, client) })
        .await
        .expect("ff6a reject test timed out");
    assert!(!matches!(live.state, super::super::State::Stopped));
    sdk.shutdown().await.unwrap();
}

#[tokio::test]
async fn ff6a_review_pause_resolves_via_control_plane_rpc_on_wayland_and_headless() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let pid = if std::process::id() == 4242 { 4243 } else { 4242 };
    let dispatch_count = Arc::new(AtomicUsize::new(0));
    let sdk = crate::sdk_adapter::host_driver();
    let driver = super::super::Driver {
        sdk: sdk.clone(),
        target: Arc::new(super::super::target::Target::for_test(pid)),
        foreground: false,
        allow_focus: false,
        image: Default::default(),
        transport: None,
        scope: super::super::new_scope(),
        mock_tool: Some(make_review_mock_tool(
            pid,
            9,
            "Send",
            dispatch_count.clone(),
        )),
    };
    let (mut live, viewer) = super::super::new_session_with_copilot(driver, true, true);
    live.takeover_capability = TakeoverHookCapability::Unavailable {
        reason: "wayland_no_global_input_hook",
    };

    let (tx, rx) = mpsc::channel(16);
    let (read, writer) = tokio::io::duplex(32 * 1024);
    let out = Output::open_async(writer, Some(FrameWriter::new().unwrap()));

    let actor = async {
        requests_with_takeover(&mut live, viewer, &out, None, rx, None)
            .await
            .unwrap();
        out.finish().await.unwrap();
    };
    let client = async {
        let mut input = Receiver::new(BufReader::new(read));

        tx.send(serde_json::from_value(
            json!({"jsonrpc":"2.0","method":"initialize","id":1}),
        ))
        .await
        .unwrap();
        assert!(matches!(
            input.receive().await.unwrap().unwrap().message,
            Event::Reply(v) if v["id"] == 1
        ));

        // Idle cua/review_decision must fail cleanly with -32000.
        tx.send(serde_json::from_value(json!({
            "jsonrpc":"2.0","method":"cua/review_decision","id":2,
            "params":{"review_id":"rev-none","decision":"confirm"}
        })))
        .await
        .unwrap();
        let Event::Reply(idle_err) = input.receive().await.unwrap().unwrap().message else {
            panic!("expected idle error reply");
        };
        assert_eq!(idle_err["error"]["code"], -32000);

        // Observe initial view 1.
        tx.send(serde_json::from_value(json!({
            "jsonrpc":"2.0","method":"tools/call","id":3,
            "params":{"name":"computer","arguments":{}}
        })))
        .await
        .unwrap();
        let Event::Reply(obs) = input.receive().await.unwrap().unwrap().message else {
            panic!("expected observe reply");
        };
        assert_eq!(obs["result"]["_meta"]["ai.cua/live"]["view"], 1);

        // Case 1: Confirm via control-plane RPC (with mismatched review_id rejected first).
        tx.send(serde_json::from_value(json!({
            "jsonrpc":"2.0","method":"tools/call","id":4,
            "params":{"name":"computer","arguments":{"view":1,"actions":[{"click":{"row":0}}]}}
        })))
        .await
        .unwrap();
        let Event::Notice(rev_confirm) = input.receive().await.unwrap().unwrap().message else {
            panic!("expected review_required notice for Send");
        };
        assert_eq!(rev_confirm["method"], "notifications/cua/review_required");
        let review_id = rev_confirm["params"]["review_id"]
            .as_str()
            .expect("review_id")
            .to_owned();
        assert_eq!(dispatch_count.load(Ordering::SeqCst), 0);

        // Wrong review_id must be refused and keep the gate paused.
        tx.send(serde_json::from_value(json!({
            "jsonrpc":"2.0","method":"cua/review_decision","id":5,
            "params":{"review_id":"rev-wrong","decision":"confirm"}
        })))
        .await
        .unwrap();
        let Event::Reply(wrong_id) = input.receive().await.unwrap().unwrap().message else {
            panic!("expected wrong review_id error reply");
        };
        assert_eq!(wrong_id["error"]["code"], -32000);
        assert_eq!(dispatch_count.load(Ordering::SeqCst), 0);

        // Matching Confirm unblocks dispatch.
        tx.send(serde_json::from_value(json!({
            "jsonrpc":"2.0","method":"cua/review_decision","id":6,
            "params":{"review_id":review_id,"decision":"confirm"}
        })))
        .await
        .unwrap();
        let Event::Reply(rpc_ok) = input.receive().await.unwrap().unwrap().message else {
            panic!("expected RPC confirm reply");
        };
        assert_eq!(rpc_ok["id"], 6);
        assert_eq!(rpc_ok["result"]["accepted"], true);
        assert_eq!(rpc_ok["result"]["decision"], "confirm");

        let Event::Reply(turn_ok) = input.receive().await.unwrap().unwrap().message else {
            panic!("expected confirmed turn reply");
        };
        assert_eq!(turn_ok["id"], 4);
        assert_eq!(turn_ok["result"]["isError"], false);
        assert_eq!(
            turn_ok["result"]["_meta"]["ai.cua/live"]["timeline"]["outcome"]["guard_verdict"],
            "review_confirmed"
        );
        assert_eq!(dispatch_count.load(Ordering::SeqCst), 1);

        // Case 2: Reject via control-plane RPC -> 0 additional dispatches.
        tx.send(serde_json::from_value(json!({
            "jsonrpc":"2.0","method":"tools/call","id":7,
            "params":{"name":"computer","arguments":{"view":2,"actions":[{"click":{"row":0}}]}}
        })))
        .await
        .unwrap();
        let Event::Notice(rev_reject) = input.receive().await.unwrap().unwrap().message else {
            panic!("expected second review_required notice");
        };
        let review_id_2 = rev_reject["params"]["review_id"]
            .as_str()
            .expect("review_id_2")
            .to_owned();

        tx.send(serde_json::from_value(json!({
            "jsonrpc":"2.0","method":"cua/review_decision","id":8,
            "params":{"review_id":review_id_2,"decision":"reject"}
        })))
        .await
        .unwrap();
        let Event::Reply(rpc_rej) = input.receive().await.unwrap().unwrap().message else {
            panic!("expected RPC reject reply");
        };
        assert_eq!(rpc_rej["id"], 8);
        assert_eq!(rpc_rej["result"]["accepted"], true);
        assert_eq!(rpc_rej["result"]["decision"], "reject");

        let Event::Reply(turn_rej) = input.receive().await.unwrap().unwrap().message else {
            panic!("expected rejected turn reply");
        };
        assert_eq!(turn_rej["id"], 7);
        assert_eq!(turn_rej["result"]["isError"], true);
        assert_eq!(
            turn_rej["result"]["_meta"]["ai.cua/live"]["error"]["code"],
            "review_rejected"
        );
        assert_eq!(
            turn_rej["result"]["_meta"]["ai.cua/live"]["timeline"]["outcome"]["guard_verdict"],
            "review_rejected"
        );
        assert_eq!(dispatch_count.load(Ordering::SeqCst), 1);

        drop(tx);
        assert!(input.receive().await.unwrap().is_none());
    };

    tokio::time::timeout(Duration::from_secs(5), async { tokio::join!(actor, client) })
        .await
        .expect("ff6a rpc test timed out");
    sdk.shutdown().await.unwrap();
}
