// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Cua AI, Inc.

//! Shared request actor for daemon sessions and direct live MCP. Read
//! commands during an action so Stop, cancellation and previews do not
//! queue behind it. Only the compatibility edges emit raw MCP.
//!
//! With `--pid` it serves only `computer`, and a Stop, cancellation or
//! disconnect ends the session. The desktop surface adds `apps` and `browser`.
//! All three share the runtime's registry. A Stop or
//! cancellation interrupts the live turn and clears the selection while
//! keeping the desktop session open. A v1 tools-only connection uses
//! the daemon's ordinary call boundary, with no live selection or routers.

use super::{apps, browser, overlay, preview, program, review, text, Journal, Live};
use crate::{
    direct::{DirectTransport, Registry},
    SdkAdapter,
};
use anyhow::Result;
use cua_driver_contract::{
    ActuationProfile, OverlayInput, ReviewDecision, SessionArbitrationState, Tier2Mode,
};
use cua_driver_core::{
    image_defaults::ImageDefaults,
    ipc::lanes::{
        Admitted, Commands, Dispatch, FrameWriter, Lines, Message as Event, TargetEpoch,
        MAX_COMMAND,
    },
    live_telemetry::LiveProfile,
    mcp_skills, mcp_wire,
    protocol::{initialize_result, Request, Response},
    tier2_guard::tier2_mode_as_str,
    user_takeover::{
        monotonic_now_us, ArbitrationDecision, HudBounds, HumanInputEvent, KillSwitchChord,
        ReviewHudGeometry, ReviewInputOutcome, TakeoverArbiter, TakeoverHookCapability,
        TakeoverYield,
    },
};
use serde_json::{json, Value};
use std::io::{self, BufRead, Read};
use std::sync::Arc;
use tokio::io::{AsyncBufRead, AsyncWrite};
use tokio::sync::mpsc;

mod media;
mod output;
#[cfg(test)]
mod tests;
pub(crate) use media::to_stdio;
use output::Output;

type Message = serde_json::Result<Request>;

/// The registry side of the desktop surface.
pub struct Desktop {
    direct: Arc<DirectTransport>,
    pub(super) browser: Option<browser::Access>,
    // Some for the full registry. Packed sessions are the only ones
    // that expose the live actor, preview and selection tools.
    registry: Option<Registry>,
}

enum Call {
    Turn(program::Turn),
    Apps(apps::Request),
    Browser(browser::Request),
    Overlay(OverlayInput),
    Forward(Request),
}

enum Interrupt {
    Cancel,
    Stop(Admitted),
    Takeover(TakeoverYield),
}

pub(super) struct TakeoverRuntime {
    arbiter: TakeoverArbiter,
    events: mpsc::Receiver<HumanInputEvent>,
    _hook: Option<super::os::TakeoverHookHandle>,
    _bridge: Option<std::thread::JoinHandle<()>>,
    #[cfg(test)]
    review_geometry_override: Option<ReviewHudGeometry>,
}

impl TakeoverRuntime {
    fn start_live(live: &mut Live) -> Option<Self> {
        if !live.copilot {
            return None;
        }
        let arbiter = TakeoverArbiter::with_defaults();
        let kill_switch = KillSwitchChord::default_for_platform(super::os::contract_platform());
        let (std_tx, std_rx) = std::sync::mpsc::sync_channel::<HumanInputEvent>(64);
        let (capability, hook) = super::os::start_takeover_hook(kill_switch, std_tx);
        live.takeover_capability = capability;
        let (tokio_tx, tokio_rx) = mpsc::channel::<HumanInputEvent>(64);
        let bridge = hook.as_ref().map(|_| {
            std::thread::Builder::new()
                .name("cua-takeover-bridge".into())
                .spawn(move || {
                    while let Ok(event) = std_rx.recv() {
                        if tokio_tx.try_send(event).is_err() && tokio_tx.is_closed() {
                            break;
                        }
                    }
                })
                .ok()
        });
        Some(Self {
            arbiter,
            events: tokio_rx,
            _hook: hook,
            _bridge: bridge.flatten(),
            #[cfg(test)]
            review_geometry_override: None,
        })
    }

    #[cfg(test)]
    pub(super) fn for_test(
        arbiter: TakeoverArbiter,
        events: mpsc::Receiver<HumanInputEvent>,
    ) -> Self {
        Self {
            arbiter,
            events,
            _hook: None,
            _bridge: None,
            review_geometry_override: None,
        }
    }

    #[cfg(test)]
    pub(super) fn for_test_with_review_geometry(
        arbiter: TakeoverArbiter,
        events: mpsc::Receiver<HumanInputEvent>,
        geometry: ReviewHudGeometry,
    ) -> Self {
        Self {
            arbiter,
            events,
            _hook: None,
            _bridge: None,
            review_geometry_override: Some(geometry),
        }
    }

    fn has_live_hook(&self) -> bool {
        self._hook.is_some()
    }
}

struct ActiveReview {
    req: review::ReviewRequest,
    deadline: tokio::time::Instant,
}

fn review_geometry(takeover: &Option<TakeoverRuntime>) -> Option<ReviewHudGeometry> {
    #[cfg(test)]
    if let Some(geom) = takeover.as_ref().and_then(|rt| rt.review_geometry_override) {
        return Some(geom);
    }
    #[cfg(not(test))]
    let _ = takeover;
    cursor_overlay::OVERLAY.active_review_hud_geometry()
}

async fn wait_review_deadline(deadline: Option<tokio::time::Instant>) {
    match deadline {
        Some(deadline) => tokio::time::sleep_until(deadline).await,
        None => std::future::pending().await,
    }
}

fn enter_review(
    req: review::ReviewRequest,
    active_review: &mut Option<ActiveReview>,
    takeover: &mut Option<TakeoverRuntime>,
    out: &Output,
) -> Result<()> {
    let hud_req = review::build_review_hud_request(&req.prompt, req.target_rect, req.timeout);
    let _ = cursor_overlay::OVERLAY.show_review_hud(&req.session_key, hud_req);
    let geom = review_geometry(takeover);
    if let Some(rt) = takeover.as_mut() {
        rt.arbiter.enter_review_pause(geom.map(|g| g.hud));
    }
    out.event(Event::Notice(json!({
        "jsonrpc": "2.0",
        "method": "notifications/cua/review_required",
        "params": req.prompt,
    })))?;
    let deadline = tokio::time::Instant::now() + req.timeout;
    *active_review = Some(ActiveReview { req, deadline });
    Ok(())
}

fn finish_review(
    active_review: &mut Option<ActiveReview>,
    takeover: &mut Option<TakeoverRuntime>,
    resolution: review::ReviewResolution,
) {
    if let Some(active) = active_review.take() {
        cursor_overlay::OVERLAY.clear_review_hud(Some(&active.req.session_key));
        if let Some(rt) = takeover
            .as_mut()
            .filter(|_| !matches!(resolution, review::ReviewResolution::ExternalTakeover(_)))
        {
            rt.arbiter.exit_review_pause();
        }
        let _ = active.req.reply.send(resolution);
    }
}

fn handle_review_decision_rpc(
    req: &Request,
    id: Value,
    active_review: &mut Option<ActiveReview>,
    takeover: &mut Option<TakeoverRuntime>,
) -> Response {
    let input = match review::parse_review_decision_request(req) {
        Ok(input) => input,
        Err(message) => return Response::error(id, -32602, message),
    };
    let matches_active = active_review
        .as_ref()
        .is_some_and(|active| active.req.prompt.review_id == input.review_id);
    if !matches_active {
        return Response::error(id, -32000, "no matching active review");
    }
    let resolution = match input.decision {
        ReviewDecision::Confirm => review::ReviewResolution::Confirmed,
        ReviewDecision::Reject => review::ReviewResolution::Rejected,
    };
    finish_review(active_review, takeover, resolution);
    Response::ok(
        id,
        json!({
            "review_id": input.review_id,
            "accepted": true,
            "decision": input.decision,
        }),
    )
}

async fn recv_takeover_event(takeover: &mut Option<TakeoverRuntime>) -> Option<HumanInputEvent> {
    match takeover.as_mut() {
        Some(rt) => rt.events.recv().await,
        None => std::future::pending().await,
    }
}

impl Desktop {
    pub async fn load(sdk: Arc<cua_driver_sdk::CuaDriver>) -> Result<Self> {
        let direct = DirectTransport::open(sdk).await?;
        Ok(Self::from_direct(direct))
    }

    pub fn from_adapter(sdk: Arc<SdkAdapter>) -> Self {
        Self::from_direct(DirectTransport::from_adapter(sdk))
    }

    pub fn registry(sdk: Arc<SdkAdapter>, registry: Registry) -> Self {
        Self {
            direct: Arc::new(DirectTransport::from_adapter(sdk)),
            registry: Some(registry),
            browser: None,
        }
    }

    fn from_direct(direct: DirectTransport) -> Self {
        // The policy-filtered legacy inventory gates every packed tool.
        let listed = direct.sdk.inventory();
        let tools = listed["tools"].as_array().map_or(&[][..], Vec::as_slice);
        let lists = |name: &str| tools.iter().any(|t| t["name"] == name);
        let browser = if lists("get_browser_state") && lists("browser_cdp") {
            browser::Access::configured(lists("browser_prepare"))
        } else {
            None
        };
        Self {
            direct: Arc::new(direct),
            browser,
            registry: None,
        }
    }

    pub(super) fn lists(&self, name: &str) -> bool {
        self.direct.sdk.inventory()["tools"]
            .as_array()
            .is_some_and(|tools| tools.iter().any(|tool| tool["name"] == name))
    }

    fn route(&self, req: &Request, name: &str, args: Value) -> Result<Call, String> {
        // Packed clients must use live tab selection and policy checks.
        if name.starts_with("browser_")
            || name == "get_browser_state"
            || !self.direct.sdk.is_known_tool(name)
        {
            return Err("unknown tool".into());
        }
        // Preserve the protocol era when forwarding unlisted registry calls.
        let mut params = json!({"name":name,"arguments":args});
        if let Some(meta) = req.params.as_ref().and_then(|p| p.get("_meta")) {
            params["_meta"] = meta.clone();
        }
        Ok(Call::Forward(Request {
            jsonrpc: "2.0".into(),
            id: req.id.clone(),
            method: "tools/call".into(),
            params: Some(params),
        }))
    }

    async fn forward(&self, request: Request) -> Response {
        let id = request.id.clone().unwrap_or_default();
        let lifecycle = request
            .params
            .as_ref()
            .and_then(|p| p["name"].as_str())
            .is_some_and(crate::dispatch::is_session_lifecycle_tool);
        // Poll the platform registry on its own task. Some backends do
        // synchronous work before yielding, and their deep call stacks
        // must not include the entire live actor and connection dispatcher.
        let direct = self.direct.clone();
        let registry = self.registry;
        let task = tokio::spawn(async move {
            match registry {
                Some(registry) => direct.daemon_call(request, registry).await,
                None => direct.call(request, false).await,
            }
        });
        // A partially committed session transition must finish its
        // tombstone bookkeeping. Other calls abort at the next yield.
        struct Cancel(tokio::task::AbortHandle);
        impl Drop for Cancel {
            fn drop(&mut self) {
                self.0.abort();
            }
        }
        let _cancel = (!lifecycle).then(|| Cancel(task.abort_handle()));
        task.await
            .unwrap_or_else(|_| Response::error(id, -32603, "tool worker stopped"))
    }

    /// The connection's transport session, carried by every call on it.
    pub fn transport(&self) -> &str {
        self.direct.transport()
    }
}

fn tools(desktop: Option<&Desktop>, copilot: bool) -> Value {
    if desktop.is_some_and(|d| d.registry.is_some()) {
        return Value::Null; // Borrow the SDK inventory on demand.
    }
    // Advertise the platform surface independently of the connection's
    // foreground grant. Check that grant again at dispatch.
    let mut tools = program::inventory(super::os::menus(true), desktop.is_some());
    let list = tools["tools"].as_array_mut().expect("tool list");
    if let Some(desktop) = desktop {
        list.insert(
            0,
            apps::tool(desktop.lists("launch_app"), desktop.browser.is_some()),
        );
        if desktop.browser.is_some() {
            list.push(browser::tool());
        }
    }
    if copilot {
        list.push(overlay::tool());
    }
    tools
}

fn parse_call(
    req: &Request,
    desktop: Option<&Desktop>,
    image: ImageDefaults,
    copilot: bool,
) -> Result<Call, String> {
    let call = req.tool_call().map_err(|_| "missing tool")?;
    match (call.name.as_str(), desktop) {
        ("computer", _) => serde_json::from_value(call.args)
            .map(Call::Turn)
            .map_err(|e| format!("Invalid program, nothing sent: {e}")),
        ("overlay", _) if copilot => {
            let input: OverlayInput = serde_json::from_value(call.args)
                .map_err(|e| format!("Invalid overlay request, nothing sent: {e}"))?;
            input
                .validate()
                .map_err(|e| format!("Invalid overlay request, nothing sent: {e}"))?;
            Ok(Call::Overlay(input))
        }
        ("apps", Some(_)) => serde_json::from_value(call.args)
            .map(Call::Apps)
            .map_err(|e| format!("Invalid apps request, nothing sent: {e}")),
        ("browser", Some(d)) if d.browser.is_some() => browser::Request::parse(&call.args, image)
            .map(Call::Browser)
            .map_err(|e| format!("Invalid browser request, nothing sent: {e}")),
        (name, Some(desktop)) => desktop.route(req, name, call.args),
        (_, None) => Err("unknown tool".into()),
    }
}

fn progress(out: &Output, token: &Value, step: usize, total: usize, ok: bool) -> Result<()> {
    out.event(Event::Notice(
        json!({"jsonrpc":"2.0","method":"notifications/progress","params":{
            "progressToken":token, "progress":step, "total":total,
            "message":if ok {"Step returned OK"} else {"Step failed"}
        }}),
    ))
}

fn admit(
    out: &Output,
    commands: &mut Commands,
    message: Message,
    active: Option<&Value>,
) -> Result<Dispatch> {
    let Ok(req) = message else {
        out.send(Response::parse_error())?;
        return Ok(Dispatch::Ignore);
    };
    match commands.admit(req, active) {
        Ok(dispatch) => Ok(dispatch),
        Err(reply) => {
            out.send(reply)?;
            Ok(Dispatch::Ignore)
        }
    }
}

fn skill_request(req: &Request) -> bool {
    match req.method.as_str() {
        "skills/list" | "skills/get" => true,
        "resources/read" => req
            .params
            .as_ref()
            .and_then(|p| p["uri"].as_str())
            .is_some_and(|uri| uri.starts_with("skill://")),
        _ => false,
    }
}

#[derive(Clone, Copy)]
struct CopilotCapabilities {
    takeover: TakeoverHookCapability,
    actuation_profile: ActuationProfile,
    tier2_mode: Tier2Mode,
    tier2_ready: bool,
}

/// Every request except a tool call. Resource reads see the last published
/// preview or the compiled-in skill pack and have no access to the actor or
/// its SDK, so they are served even while a call runs.
#[allow(clippy::too_many_arguments)]
async fn answer(
    req: &Request,
    id: Value,
    viewer: &mut preview::Viewer,
    tools: &Value,
    desktop: Option<&Desktop>,
    busy: bool,
    era: mcp_wire::ProtocolEra,
    copilot: Option<CopilotCapabilities>,
) -> (Response, Option<Value>) {
    if let Some(d) = desktop.filter(|d| d.registry.is_some()) {
        if let Some(reply) = mcp_wire::handle_metadata_request(req, id.clone()) {
            return (reply, None);
        }
        let reply = match req.method.as_str() {
            "tools/list" => Response::ok(id, d.direct.sdk.tools_list().await),
            "initialize" if era == mcp_wire::ProtocolEra::Legacy => {
                Response::ok(id, initialize_result())
            }
            "tools/call" if busy => {
                Response::error(id, -32000, "A call is in progress. No actions queued.")
            }
            method => Response::method_not_found(id, method),
        };
        return (reply, None);
    }
    let browser = desktop.and_then(|d| d.browser.as_ref());
    let desktop = desktop.is_some();
    if desktop && skill_request(req) {
        if let Some(reply) = mcp_skills::handle_packed(req, id.clone()) {
            return (reply, None);
        }
    }
    match req.method.as_str() {
        "ping" => (Response::ok(id, json!({})), None),
        "resources/list" if desktop => {
            let mut resources = vec![preview::resource()];
            resources.extend(
                mcp_skills::packed_resources()
                    .as_array()
                    .into_iter()
                    .flatten()
                    .cloned(),
            );
            (Response::ok(id, json!({"resources":resources})), None)
        }
        "desktop/watch" | "desktop/unwatch" => (viewer.request(req, id), None),
        "subscriptions/listen" | "subscriptions/cancel" => viewer.request_with_notice(req, id),
        method if method.starts_with("resources/") => (viewer.request(req, id), None),
        "tools/list" => (Response::ok(id, tools.clone()), None),
        _ if busy => (
            Response::error(id, -32000, "A turn is in progress. No actions queued."),
            None,
        ),
        "initialize" | "server/discover" => {
            let mut info = initialize_result();
            if req.method == "server/discover" {
                info = json!({"supportedVersions":[mcp_wire::MODERN_PROTOCOL_VERSION]});
            }
            if desktop {
                info["capabilities"] = mcp_wire::server_capabilities();
                info["capabilities"]["resources"]["subscribe"] = json!(true);
                info["instructions"] = json!(if let Some(access) = browser {
                    access.instructions()
                } else {
                    "Select a PID with apps, then use computer."
                });
            } else {
                info["capabilities"] = json!({"tools":{},"resources":{"subscribe":true}});
                info["instructions"] = json!("Use computer for the authorized app.");
            }
            if let Some(cap) = copilot {
                info["capabilities"]["experimental"] = json!({
                    "ai.cua/copilot": {
                        "profile": "copilot",
                        "takeover_hook": cap.takeover.as_str(),
                        "actuation_profile": cap.actuation_profile,
                        "overlay": true,
                        "guide_mode": true,
                        "tier1_guard": true,
                        "tier2_mode": tier2_mode_as_str(cap.tier2_mode),
                        "tier2_ready": cap.tier2_ready,
                        "review_pause": true,
                    }
                });
            }
            (Response::ok(id, info), None)
        }
        method => (Response::method_not_found(id, method), None),
    }
}

#[allow(clippy::too_many_arguments)]
async fn send_metadata(
    out: &Output,
    req: &Request,
    id: Value,
    viewer: &mut preview::Viewer,
    tools: &Value,
    desktop: Option<&Desktop>,
    busy: bool,
    era: mcp_wire::ProtocolEra,
    copilot: Option<CopilotCapabilities>,
) -> Result<()> {
    let streaming = viewer.streaming();
    let (reply, notice) = answer(req, id, viewer, tools, desktop, busy, era, copilot).await;
    if streaming && !viewer.streaming() {
        out.clear_preview();
    }
    if let Some(notice) = notice {
        out.event(Event::Notice(notice))?;
    }
    out.send(mcp_wire::finish_response(era, &req.method, reply))
}

fn read_stdin() -> mpsc::Receiver<Message> {
    let (tx, rx) = mpsc::channel(1);
    std::thread::spawn(move || {
        let mut input = std::io::stdin().lock();
        loop {
            let mut line = String::new();
            if !matches!(
                input.by_ref().take(65537).read_line(&mut line),
                Ok(1..=65536)
            ) {
                break;
            }
            if tx.blocking_send(serde_json::from_str(&line)).is_err() {
                break;
            }
        }
    });
    rx
}

fn read_async<R: AsyncBufRead + Unpin + Send + 'static>(
    input: R,
    limit: usize,
) -> mpsc::Receiver<Message> {
    let (tx, rx) = mpsc::channel(1);
    tokio::spawn(async move {
        let mut input = Lines::new(input, limit);
        loop {
            let line = tokio::select! {
                _ = tx.closed() => break,
                read = input.next() => match read { Ok(Some(line)) => line, _ => break },
            };
            if tx.send(serde_json::from_slice(&line)).await.is_err() {
                break;
            }
        }
    });
    rx
}

pub async fn serve(
    live: &mut Live,
    viewer: preview::Viewer,
    desktop: Option<&Desktop>,
) -> Result<()> {
    let out = Output::open(io::stdout())?;
    serve_with(live, viewer, desktop, read_stdin(), out).await
}

pub async fn serve_io<R, W>(
    live: &mut Live,
    mut viewer: preview::Viewer,
    desktop: Option<&Desktop>,
    reader: R,
    writer: W,
    frames: Option<FrameWriter>,
) -> Result<()>
where
    R: AsyncBufRead + Unpin + Send + 'static,
    W: AsyncWrite + Unpin + Send + 'static,
{
    viewer.native = frames.is_some();
    let limit = if desktop.is_some_and(|d| d.registry.is_some()) {
        MAX_COMMAND
    } else {
        65536
    };
    let out = Output::open_async(writer, frames);
    serve_with(live, viewer, desktop, read_async(reader, limit), out).await
}

async fn serve_with(
    live: &mut Live,
    viewer: preview::Viewer,
    desktop: Option<&Desktop>,
    rx: mpsc::Receiver<Message>,
    out: Output,
) -> Result<()> {
    let result = tokio::select! {
        biased;
        _ = out.closed() => Err(anyhow::anyhow!("live output closed")),
        // One allocation per session keeps the whole actor out of the
        // listener's future, including both arms of the upgrade handshake.
        result = Box::pin(requests(live, viewer, &out, desktop, rx)) => result,
    };
    // Revoke the camera and input grants before waiting for terminal
    // receipts. Dropping a sender cannot unblock a thread inside write().
    live.stop().await;
    result?;
    out.finish().await
}

/// Run one admitted call. A forwarded call answers for itself; the others
/// report through the journal.
async fn run(
    live: &mut Live,
    call: Call,
    desktop: Option<&Desktop>,
    log: &mut Journal,
) -> Option<Response> {
    match call {
        Call::Turn(turn) => live.turn(turn, log).await,
        Call::Overlay(input) => live.apply_overlay(input, log),
        Call::Browser(request) => {
            let desktop = desktop.expect("browser requires desktop surface");
            Box::pin(browser::run(live, desktop, request, log)).await;
        }
        Call::Apps(request) => match live
            .apps(request, desktop.expect("apps requires desktop surface"))
            .await
        {
            Ok(message) => log.push(message),
            Err(error) => log.fail(error.to_string()),
        },
        Call::Forward(request) => {
            return Some(
                desktop
                    .expect("forwarded call requires desktop surface")
                    .forward(request)
                    .await,
            )
        }
    }
    None
}

async fn requests(
    live: &mut Live,
    viewer: preview::Viewer,
    out: &Output,
    desktop: Option<&Desktop>,
    rx: mpsc::Receiver<Message>,
) -> Result<()> {
    let takeover = TakeoverRuntime::start_live(live);
    requests_with_takeover(live, viewer, out, desktop, rx, takeover).await
}

#[allow(clippy::too_many_arguments)]
async fn requests_with_takeover(
    live: &mut Live,
    mut viewer: preview::Viewer,
    out: &Output,
    desktop: Option<&Desktop>,
    mut rx: mpsc::Receiver<Message>,
    mut takeover: Option<TakeoverRuntime>,
) -> Result<()> {
    let tools = tools(desktop, live.copilot);
    let mut protocol = Commands::default();
    let registry = desktop.filter(|d| d.registry.is_some());
    let mut observed =
        desktop.is_none() || registry.is_some_and(|d| matches!(d.registry, Some(Registry::Cli)));
    let desktop_state = cua_driver_core::desktop_state::desktop();
    let mut seen = desktop_state.snapshot();
    let mut warned = None;
    let mut takeover_open = takeover.is_some();
    loop {
        let check = viewer.streaming() && live.ready().is_some_and(|(v, _)| Some(v.id) != warned);
        let mut drain_idle_takeover =
            takeover_open && takeover.as_ref().is_some_and(TakeoverRuntime::has_live_hook);
        let incoming = async {
            loop {
                tokio::select! {
                    biased;
                    message = rx.recv() => return Ok::<_, anyhow::Error>(message),
                    notice = viewer.notification() => out.update(notice)?,
                    event = recv_takeover_event(&mut takeover), if drain_idle_takeover => {
                        if event.is_none() {
                            takeover_open = false;
                            drain_idle_takeover = false;
                        }
                    }
                }
            }
        };
        let message = tokio::select! {
            biased;
            message = incoming => message?,
            _ = async {
                if let Some((_, camera)) = live.ready() {
                    tokio::select! {
                        _ = desktop_state.structure_changed(&mut seen, std::time::Duration::from_millis(80)) => {}
                        _ = camera.wait_for_end() => {}
                    }
                }
            }, if check => {
                let Some((view, camera)) = live.ready() else { continue };
                let windows = live.windows(&mut Journal::new(0)).await;
                let reason = if !windows.is_ok_and(|w| super::stable(&live.windows, &w, view.window)) {
                    "structure"
                } else if camera.ended() {
                    "stream_ended"
                } else {
                    continue;
                };
                warned = Some(view.id);
                out.event(Event::Interrupted { epoch: TargetEpoch(view.id), reason: reason.into() })?;
                continue;
            }
        };
        let Some(message) = message else {
            return Ok(());
        };
        let Admitted {
            request: req,
            id,
            era,
        } = match admit(out, &mut protocol, message, None)? {
            Dispatch::Request(call) | Dispatch::Stop(call) => call,
            _ => continue,
        };
        let copilot_cap = live.copilot.then_some(CopilotCapabilities {
            takeover: live.takeover_capability,
            actuation_profile: live.actuation_profile,
            tier2_mode: live.tier2_mode(),
            tier2_ready: live.tier2_ready(),
        });
        if req.method == "stop" {
            live.stop().await;
            out.epoch(0);
            out.send(mcp_wire::finish_response(
                era,
                &req.method,
                Response::ok(id, json!({"stopped":true})),
            ))?;
            if live.scoped {
                return Ok(());
            }
            continue;
        }
        if req.method == "cua/review_decision" {
            let reply = Response::error(id, -32000, "no active review pause");
            out.send(mcp_wire::finish_response(era, &req.method, reply))?;
            continue;
        }
        if req.method != "tools/call" {
            if !observed {
                if let Some(metadata) = req.initialize_metadata() {
                    cua_driver_core::server::observe_session_started(metadata);
                    observed = true;
                }
            }
            send_metadata(
                out,
                &req,
                id,
                &mut viewer,
                &tools,
                desktop,
                false,
                era,
                copilot_cap,
            )
            .await?;
            continue;
        }
        // An interrupted worker can still be unwinding a native call.
        // The single worker holds the only additional transport reference.
        if desktop.is_some_and(|d| Arc::strong_count(&d.direct) > 1) {
            out.send(Response::error(
                id,
                -32000,
                "Previous call still stopping. No actions queued.",
            ))?;
            continue;
        }
        let token = req.params.as_ref().unwrap_or(&Value::Null)["_meta"]["progressToken"].clone();
        let method = req.method.clone();
        let streaming = req
            .params
            .as_ref()
            .is_some_and(|p| p["_meta"]["ai.cua/stream"] == true);
        let call = if let Some(d) = registry {
            if let Err(reply) =
                mcp_wire::validate_tool_call(&req, id.clone(), era, d.direct.sdk.inventory())
            {
                out.send(reply)?;
                continue;
            }
            Call::Forward(req)
        } else {
            match parse_call(&req, desktop, live.driver.image, live.copilot) {
                Ok(call) => call,
                Err(message) => {
                    let reply = Response::error(id, -32602, message);
                    out.send(mcp_wire::finish_response(era, &req.method, reply))?;
                    continue;
                }
            }
        };
        let total = match &call {
            Call::Turn(turn) => turn.actions.len(),
            Call::Browser(request) => request.len(),
            _ => 0,
        };
        if matches!(call, Call::Turn(_) | Call::Browser(_)) && streaming {
            let reply = Response::error(
                id,
                -32602,
                if cfg!(feature = "experimental-realtime") {
                    "ai.cua/stream removed; send a complete action batch"
                } else {
                    "ai.cua/stream requires the experimental-realtime feature"
                },
            );
            out.send(mcp_wire::finish_response(era, &method, reply))?;
            continue;
        }
        if let Some(rt) = takeover.as_mut() {
            if rt.arbiter.state() == SessionArbitrationState::PausedByUser {
                rt.arbiter.resume();
            } else {
                rt.arbiter.reset_pointer_anchor();
            }
        }
        let mut log = Journal::new(total);
        if live.copilot {
            log.set_profile(LiveProfile::RealtimeCopilot);
        }
        #[cfg(test)]
        if let Some(path) = &live.telemetry_path_override {
            log.set_telemetry_path_override(Some(path.clone()));
        }
        #[cfg(feature = "experimental-realtime")]
        let push = viewer.push;
        // At most one receipt per admitted action. A viewer cannot
        // back up native dispatch by requesting per-step progress.
        let (tx, mut steps) = mpsc::channel(12);
        if total > 0 && (token.is_string() || token.is_i64() || token.is_u64()) {
            log.progress = Some(tx);
        }
        // Keep the journal outside the future. On stop or user takeover,
        // drop the in-flight call first, then release held input before
        // writing any response (even to a client that stopped reading).
        let is_copilot = live.copilot;
        let current_epoch = live.views;
        let (review_tx, mut review_rx) = mpsc::channel::<review::ReviewRequest>(4);
        if is_copilot {
            live.review_tx = Some(review_tx);
        } else {
            drop(review_tx);
        }
        let mut active_review: Option<ActiveReview> = None;
        let mut closed = false;
        let outcome = {
            let running = async {
                #[cfg(feature = "experimental-realtime")]
                if live.push != push && matches!(&call, Call::Turn(turn) if !turn.stop) {
                    for session in ["live-actor", "live-lookup"] {
                        let result = super::invoke(
                            &live.driver,
                            "set_agent_cursor",
                            json!({"session":session, "enabled":!push}),
                        )
                        .await?;
                        anyhow::ensure!(!result.is_error, "cannot configure cursor overlay");
                    }
                    live.push = push;
                }
                Ok::<_, anyhow::Error>(run(live, call, desktop, &mut log).await)
            };
            tokio::pin!(running);
            loop {
                tokio::select! {
                    biased;
                    message = rx.recv() => {
                        let Some(message) = message else {
                            closed = true;
                            finish_review(
                                &mut active_review,
                                &mut takeover,
                                review::ReviewResolution::Cancelled,
                            );
                            break Err(Interrupt::Cancel);
                        };
                        match admit(out, &mut protocol, message, Some(&id))? {
                            Dispatch::Cancel => {
                                finish_review(
                                    &mut active_review,
                                    &mut takeover,
                                    review::ReviewResolution::Cancelled,
                                );
                                break Err(Interrupt::Cancel);
                            }
                            Dispatch::Stop(stop) => {
                                finish_review(
                                    &mut active_review,
                                    &mut takeover,
                                    review::ReviewResolution::Cancelled,
                                );
                                break Err(Interrupt::Stop(stop));
                            }
                            Dispatch::Request(other)
                                if other.request.method == "cua/review_decision" =>
                            {
                                let reply = handle_review_decision_rpc(
                                    &other.request,
                                    other.id,
                                    &mut active_review,
                                    &mut takeover,
                                );
                                out.send(mcp_wire::finish_response(
                                    other.era,
                                    &other.request.method,
                                    reply,
                                ))?;
                            }
                            Dispatch::Request(other) => {
                                send_metadata(
                                    out,
                                    &other.request,
                                    other.id,
                                    &mut viewer,
                                    &tools,
                                    desktop,
                                    true,
                                    other.era,
                                    copilot_cap,
                                )
                                .await?;
                            }
                            Dispatch::Ignore => {}
                        }
                    },
                    Some(review_req) = review_rx.recv(),
                        if is_copilot && active_review.is_none() =>
                    {
                        enter_review(review_req, &mut active_review, &mut takeover, out)?;
                    },
                    event = recv_takeover_event(&mut takeover), if takeover_open => {
                        match event {
                            Some(event) if active_review.is_some() => {
                                let geom = review_geometry(&takeover);
                                let decision = takeover.as_mut().map(|rt| {
                                    rt.arbiter
                                        .evaluate_review_input(event, geom, monotonic_now_us())
                                });
                                match decision {
                                    Some(ReviewInputOutcome::ConfirmClick) => {
                                        finish_review(
                                            &mut active_review,
                                            &mut takeover,
                                            review::ReviewResolution::Confirmed,
                                        );
                                    }
                                    Some(ReviewInputOutcome::RejectClick) => {
                                        finish_review(
                                            &mut active_review,
                                            &mut takeover,
                                            review::ReviewResolution::Rejected,
                                        );
                                    }
                                    Some(ReviewInputOutcome::ExternalTakeover(yield_ev)) => {
                                        let unattempted = active_review
                                            .as_ref()
                                            .map_or(0, |active| active.req.unattempted_actions);
                                        let interrupt =
                                            yield_ev.into_interrupt(current_epoch, unattempted);
                                        out.event(Event::Notice(json!({
                                            "jsonrpc": "2.0",
                                            "method": "notifications/cua/interrupt",
                                            "params": interrupt,
                                        })))?;
                                        finish_review(
                                            &mut active_review,
                                            &mut takeover,
                                            review::ReviewResolution::ExternalTakeover(yield_ev),
                                        );
                                    }
                                    Some(
                                        ReviewInputOutcome::ExemptHudInteraction
                                        | ReviewInputOutcome::Ignore,
                                    )
                                    | None => {}
                                }
                            }
                            Some(event) => {
                                if let Some(rt) = takeover.as_mut() {
                                    let hud = cursor_overlay::OVERLAY
                                        .active_hud_rect()
                                        .and_then(HudBounds::from_array);
                                    rt.arbiter.update_review_hud_bounds(hud);
                                    let now_us = monotonic_now_us();
                                    if let ArbitrationDecision::Yield(yield_ev) =
                                        rt.arbiter.evaluate(event, now_us)
                                    {
                                        break Err(Interrupt::Takeover(yield_ev));
                                    }
                                }
                            }
                            None => {
                                takeover_open = false;
                            }
                        }
                    },
                    _ = wait_review_deadline(active_review.as_ref().map(|r| r.deadline)),
                        if active_review.is_some() =>
                    {
                        finish_review(
                            &mut active_review,
                            &mut takeover,
                            review::ReviewResolution::Timeout,
                        );
                    },
                    Some((n, ok)) = steps.recv() => progress(out, &token, n, total, ok)?,
                    reply = &mut running => {
                        finish_review(
                            &mut active_review,
                            &mut takeover,
                            review::ReviewResolution::Cancelled,
                        );
                        break Ok(reply?);
                    },
                    notice = viewer.notification() => out.update(notice)?,
                }
            }
        };
        live.review_tx = None;
        let reply = match outcome {
            Ok(reply) => reply,
            Err(Interrupt::Takeover(yield_ev)) => {
                // Pause the interrupted turn WITHOUT tearing down the session,
                // so the model can observe/steer on the very next request.
                if matches!(live.state, super::State::Executing) {
                    live.state = super::State::Idle;
                }
                let cleanup = cua_driver_core::desktop_state::desktop()
                    .drain_cancelled()
                    .await;
                if let Err(error) = &cleanup {
                    log.fail(error.to_string());
                    tracing::warn!(%error, "desktop cleanup after user takeover");
                }
                out.epoch(0);
                {
                    let outcome = log.outcome_mut();
                    outcome.user_takeover_triggered = true;
                    outcome.takeover_latency_us = Some(yield_ev.takeover_latency_us);
                }
                let interrupt = yield_ev.into_interrupt(live.views, log.unattempted());
                out.event(Event::Notice(json!({
                    "jsonrpc": "2.0",
                    "method": "notifications/cua/interrupt",
                    "params": interrupt,
                })))?;
                log.content.retain(|item| item["type"] == "text");
                log.set_error_code("user_takeover");
                log.fail(
                    "Paused by user takeover. Session remains open; observe or steer before retrying.",
                );
                let receipt = log.finish(None);
                out.send(mcp_wire::finish_response(
                    era,
                    &method,
                    Response::ok(id, receipt),
                ))?;
                continue;
            }
            Err(Interrupt::Cancel) => {
                live.stop().await;
                let cleanup = cua_driver_core::desktop_state::desktop()
                    .drain_cancelled()
                    .await;
                if let Err(error) = &cleanup {
                    log.fail(error.to_string());
                    tracing::warn!(%error, "desktop cleanup after cancellation");
                }
                out.epoch(0);
                if closed || live.scoped || desktop.is_none() {
                    return Ok(());
                }
                continue;
            }
            Err(Interrupt::Stop(stop)) => {
                live.stop().await;
                // Dropping the request revoked further input. A native
                // worker may still own a button release and a focus loan.
                let cleanup = cua_driver_core::desktop_state::desktop()
                    .drain_cancelled()
                    .await;
                if let Err(error) = &cleanup {
                    log.fail(error.to_string());
                    tracing::warn!(%error, "desktop cleanup after cancellation");
                }
                out.epoch(0);
                log.content.retain(|item| item["type"] == "text");
                log.fail("Stopped. Check earlier actions before retrying.");
                let receipt = log.finish(None);
                out.send(mcp_wire::finish_response(
                    era,
                    &method,
                    Response::error_with_data(
                        id,
                        -32800,
                        "Stopped. Earlier actions may have run.",
                        Some(receipt),
                    ),
                ))?;
                // Already admitted once, in its own protocol era.
                let message = if desktop.is_some() {
                    "Stopped. Use apps to select an app."
                } else {
                    "Stopped live session."
                };
                let payload = if stop.request.method == "stop" {
                    json!({"stopped":true})
                } else {
                    json!({"content":[text(message)]})
                };
                let reply = match cleanup {
                    Ok(()) => Response::ok(stop.id, payload),
                    Err(error) => Response::error(stop.id, -32000, error.to_string()),
                };
                out.send(mcp_wire::finish_response(
                    stop.era,
                    &stop.request.method,
                    reply,
                ))?;
                if closed || live.scoped || desktop.is_none() {
                    return Ok(());
                }
                continue;
            }
        };
        while let Ok((n, ok)) = steps.try_recv() {
            progress(out, &token, n, total, ok)?;
        }
        out.epoch(live.ready().map_or(0, |(v, _)| v.id));
        let reply = reply.unwrap_or_else(|| Response::ok(id, log.finish(live.ready())));
        out.send(mcp_wire::finish_response(era, &method, reply))?;
    }
}
