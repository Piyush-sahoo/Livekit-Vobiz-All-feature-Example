"""
05 - All-in-One Agent (End-to-End Flow)
========================================
A complete, production-ready outbound calling agent that combines:

  1. Machine / AMD detection       — skip voicemail, talk to humans
  2. IVR navigation (DTMF)         — get past menu trees automatically
  3. Agent-to-agent handoff        — triage → sales / billing / support specialist
  4. SIP call transfer             — forward human calls to real staff
  5. Session state (userdata)      — carry context across agent boundaries

Call lifecycle:
  ┌─────────────┐
  │  Dial out   │
  └──────┬──────┘
         │ call answered
  ┌──────▼──────┐
  │  AMD Agent  │ listens for first speech
  └──────┬──────┘
    HUMAN │          MACHINE
  ┌───────▼──────┐  ┌───────────────┐
  │ Triage Agent │  │ Voicemail     │ leave message → hangup
  └───────┬──────┘  └───────────────┘
  ┌───────▼──────────────────┐
  │ Specialist (handoff)     │  Sales / Billing / Support
  │  or SIP Transfer         │  → real human staff
  └──────────────────────────┘

All features from the previous examples are wired together here.
"""

import asyncio
import json
import logging
import os
from dataclasses import dataclass, field
from typing import Optional

from dotenv import load_dotenv
from livekit import agents, api, rtc
from livekit.agents import Agent, AgentSession, RoomInputOptions, RunContext, llm
from livekit.plugins import deepgram, noise_cancellation, openai, silero

load_dotenv(".env")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("all-in-one-agent")

OUTBOUND_TRUNK_ID = os.getenv("OUTBOUND_TRUNK_ID")
SIP_DOMAIN = os.getenv("VOBIZ_SIP_DOMAIN", "")
AMD_SILENCE_TIMEOUT = float(os.getenv("AMD_SILENCE_TIMEOUT", "4.0"))
VOICEMAIL_MESSAGE = os.getenv(
    "VOICEMAIL_MESSAGE",
    "Hello, this is Vobiz calling. Please call us back at your convenience. Thank you.",
)

DEPARTMENTS: dict[str, str] = {
    "sales":   os.getenv("TRANSFER_SALES",   "+15550001111"),
    "billing": os.getenv("TRANSFER_BILLING", "+15550002222"),
    "support": os.getenv("TRANSFER_SUPPORT", "+15550003333"),
}

DTMF_MAP: dict[str, int] = {
    **{str(i): i for i in range(10)},
    "*": 10, "#": 11,
}


# ---------------------------------------------------------------------------
# Shared session state
# ---------------------------------------------------------------------------

@dataclass
class CallState:
    phone_number: Optional[str] = None
    caller_name: Optional[str] = None
    intent: Optional[str] = None
    account_id: Optional[str] = None
    amd_result: Optional[str] = None         # "HUMAN" | "MACHINE"
    handoff_count: int = 0
    dtmf_collected: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _resolve_transfer_uri(destination: str) -> str:
    resolved = DEPARTMENTS.get(destination.lower(), destination)
    clean = resolved.replace("tel:", "").replace("sip:", "").strip()
    if "@" in clean:
        return f"sip:{clean}"
    if SIP_DOMAIN:
        return f"sip:{clean}@{SIP_DOMAIN}"
    return f"tel:{clean}"


# ---------------------------------------------------------------------------
# Specialist agents
# ---------------------------------------------------------------------------

class SalesAgent(Agent):
    def __init__(self, chat_ctx: Optional[llm.ChatContext] = None) -> None:
        kwargs = {"chat_ctx": chat_ctx} if chat_ctx else {}
        super().__init__(
            instructions="""
            You are a Vobiz Sales specialist. Help with:
            - New accounts, pricing plans, demos
            - Feature questions and comparisons

            Keep responses short. Offer to schedule a demo.
            If they have a billing/support issue, call handoff_to_triage().
            If they want to speak to a real person, call sip_transfer_to_staff().
            """,
            **kwargs,
        )

    async def on_enter(self) -> None:
        name = self.session.userdata.caller_name or "there"
        await self.session.generate_reply(
            instructions=f"Greet {name} as the Vobiz sales team. Ask about their interest."
        )

    @llm.function_tool(description="Transfer caller to triage for non-sales issues.")
    async def handoff_to_triage(self, context: RunContext[CallState]) -> Agent:
        context.userdata.handoff_count += 1
        return TriageAgent(chat_ctx=self.chat_ctx.copy(exclude_instructions=True))

    @llm.function_tool(description="Transfer the live SIP call to a real sales staff member.")
    async def sip_transfer_to_staff(self, context: RunContext[CallState]) -> str:
        return await _do_sip_transfer("sales", context)


class BillingAgent(Agent):
    def __init__(self, chat_ctx: Optional[llm.ChatContext] = None) -> None:
        kwargs = {"chat_ctx": chat_ctx} if chat_ctx else {}
        super().__init__(
            instructions="""
            You are a Vobiz Billing specialist. Handle:
            - Invoices, payments, refunds, plan changes

            Verify account ID before discussing billing. Use collect_account_id().
            If they need sales/support, call handoff_to_triage().
            If they want a real person, call sip_transfer_to_staff().
            """,
            **kwargs,
        )

    async def on_enter(self) -> None:
        name = self.session.userdata.caller_name or "there"
        await self.session.generate_reply(
            instructions=f"Introduce yourself to {name} as billing. Ask for their account ID."
        )

    @llm.function_tool(description="Record the caller's account ID.")
    async def collect_account_id(self, context: RunContext[CallState], account_id: str) -> str:
        context.userdata.account_id = account_id
        return f"Account {account_id} noted. How can I help with your billing?"

    @llm.function_tool(description="Transfer caller to triage for non-billing issues.")
    async def handoff_to_triage(self, context: RunContext[CallState]) -> Agent:
        context.userdata.handoff_count += 1
        return TriageAgent(chat_ctx=self.chat_ctx.copy(exclude_instructions=True))

    @llm.function_tool(description="Transfer the live SIP call to a real billing staff member.")
    async def sip_transfer_to_staff(self, context: RunContext[CallState]) -> str:
        return await _do_sip_transfer("billing", context)


class SupportAgent(Agent):
    def __init__(self, chat_ctx: Optional[llm.ChatContext] = None) -> None:
        kwargs = {"chat_ctx": chat_ctx} if chat_ctx else {}
        super().__init__(
            instructions="""
            You are a Vobiz Technical Support specialist. Help with:
            - Configuration, connectivity, call quality, APIs

            Ask clarifying questions. Troubleshoot step by step.
            If they need sales/billing, call handoff_to_triage().
            If they want a real person, call sip_transfer_to_staff().
            """,
            **kwargs,
        )

    async def on_enter(self) -> None:
        name = self.session.userdata.caller_name or "there"
        await self.session.generate_reply(
            instructions=f"Introduce yourself to {name} as technical support. Ask them to describe their issue."
        )

    @llm.function_tool(description="Transfer caller to triage for non-support issues.")
    async def handoff_to_triage(self, context: RunContext[CallState]) -> Agent:
        context.userdata.handoff_count += 1
        return TriageAgent(chat_ctx=self.chat_ctx.copy(exclude_instructions=True))

    @llm.function_tool(description="Transfer the live SIP call to a real support engineer.")
    async def sip_transfer_to_staff(self, context: RunContext[CallState]) -> str:
        return await _do_sip_transfer("support", context)


# ---------------------------------------------------------------------------
# Triage (entry-point after AMD)
# ---------------------------------------------------------------------------

class TriageAgent(Agent):
    def __init__(self, chat_ctx: Optional[llm.ChatContext] = None) -> None:
        kwargs = {"chat_ctx": chat_ctx} if chat_ctx else {}
        super().__init__(
            instructions="""
            You are the Vobiz receptionist. Your job:
            1. Collect the caller's first name (record_name tool).
            2. Ask what they need.
            3. Route to:
               - Sales     → transfer_to_sales()
               - Billing   → transfer_to_billing()
               - Support   → transfer_to_support()
            4. If they want a real human NOW, use sip_transfer_to_staff().
            Keep responses short and professional.
            """,
            **kwargs,
        )

    async def on_enter(self) -> None:
        ud: CallState = self.session.userdata
        if ud.handoff_count == 0:
            await self.session.generate_reply(
                instructions="Greet the caller and ask for their name."
            )
        else:
            await self.session.generate_reply(
                instructions="Welcome them back and ask if there's anything else you can help with."
            )

    @llm.function_tool(description="Record the caller's first name.")
    async def record_name(self, context: RunContext[CallState], name: str) -> str:
        context.userdata.caller_name = name
        return f"Got it, {name}. How can I help you today?"

    @llm.function_tool(description="Send DTMF tones to navigate an upstream IVR system.")
    async def send_dtmf(self, context: RunContext[CallState], digits: str) -> str:
        local = self.session.room.local_participant if hasattr(self.session, "room") else None
        if not local:
            return "Cannot send DTMF: no local participant."
        for ch in digits:
            code = DTMF_MAP.get(ch)
            if code is not None:
                await local.publish_dtmf(code=code, digit=ch)
                await asyncio.sleep(0.15)
        return f"Sent DTMF: {digits}"

    @llm.function_tool(description="Transfer to Sales specialist agent.")
    async def transfer_to_sales(self, context: RunContext[CallState]) -> tuple:
        context.userdata.intent = "sales"
        context.userdata.handoff_count += 1
        return SalesAgent(chat_ctx=self.chat_ctx.copy(exclude_instructions=True)), "Transferring to Sales"

    @llm.function_tool(description="Transfer to Billing specialist agent.")
    async def transfer_to_billing(self, context: RunContext[CallState]) -> tuple:
        context.userdata.intent = "billing"
        context.userdata.handoff_count += 1
        return BillingAgent(chat_ctx=self.chat_ctx.copy(exclude_instructions=True)), "Transferring to Billing"

    @llm.function_tool(description="Transfer to Technical Support specialist agent.")
    async def transfer_to_support(self, context: RunContext[CallState]) -> tuple:
        context.userdata.intent = "support"
        context.userdata.handoff_count += 1
        return SupportAgent(chat_ctx=self.chat_ctx.copy(exclude_instructions=True)), "Transferring to Support"

    @llm.function_tool(description="Transfer the live SIP call to a real human staff member.")
    async def sip_transfer_to_staff(self, context: RunContext[CallState], department: str = "support") -> str:
        return await _do_sip_transfer(department, context)


# ---------------------------------------------------------------------------
# Voicemail agent
# ---------------------------------------------------------------------------

class VoicemailAgent(Agent):
    def __init__(self, ctx: agents.JobContext) -> None:
        super().__init__(
            instructions="Leave a voicemail verbatim as instructed. Do not improvise.",
        )
        self._ctx = ctx

    async def on_enter(self) -> None:
        await self.session.generate_reply(
            instructions=f"Leave this exact voicemail: {VOICEMAIL_MESSAGE}"
        )
        await asyncio.sleep(2)
        logger.info("Voicemail delivered — shutting down.")
        self._ctx.shutdown()


# ---------------------------------------------------------------------------
# AMD (Machine Detection) agent
# ---------------------------------------------------------------------------

class AMDAgent(Agent):
    """
    Silent listener that classifies the answer as HUMAN or MACHINE,
    then switches to the appropriate next agent.
    """

    def __init__(self, ctx: agents.JobContext) -> None:
        super().__init__(
            instructions="""
            Silent classifier. When given text from the answered party,
            respond with exactly one word: HUMAN or MACHINE.

            MACHINE indicators: voicemail prompts, "leave a message", hold music,
            scripted auto-attendant phrases, beep tones.
            HUMAN indicators: conversational greetings, hesitations, natural speech.
            """,
            tts=None,  # AMD agent should not speak
        )
        self._ctx = ctx
        self._done = False

    async def on_enter(self) -> None:
        logger.info("AMD: waiting for first speech (timeout=%.1fs)…", AMD_SILENCE_TIMEOUT)
        try:
            await asyncio.wait_for(self._detect(), timeout=AMD_SILENCE_TIMEOUT)
        except asyncio.TimeoutError:
            logger.info("AMD: silence timeout → MACHINE assumed")
            await self._route("MACHINE")

    async def _detect(self) -> None:
        fut: asyncio.Future = asyncio.get_event_loop().create_future()

        @self.session.on("user_speech_committed")
        def _cb(msg):
            if not fut.done():
                text = msg.transcript if hasattr(msg, "transcript") else str(msg)
                fut.set_result(text)

        transcript = await fut
        logger.info("AMD first transcript: %r", transcript)

        try:
            resp = await self.session.llm.chat(
                chat_ctx=llm.ChatContext().append(role="system", text=self.instructions or "").append(
                    role="user", text=transcript
                )
            ).collect()
            label = (resp.text or "HUMAN").strip().upper()
        except Exception as exc:
            logger.warning("AMD LLM failed (%s) — defaulting to HUMAN", exc)
            label = "HUMAN"

        logger.info("AMD result: %s", label)
        await self._route(label)

    async def _route(self, label: str) -> None:
        if self._done:
            return
        self._done = True
        self.session.userdata.amd_result = label
        if "MACHINE" in label:
            self.session.update_agent(VoicemailAgent(self._ctx))
        else:
            self.session.update_agent(TriageAgent())


# ---------------------------------------------------------------------------
# SIP transfer helper (shared across all agents)
# ---------------------------------------------------------------------------

async def _do_sip_transfer(department: str, context: RunContext[CallState]) -> str:
    """Perform a SIP REFER transfer to a staff phone number."""
    session: AgentSession = context.session  # type: ignore[attr-defined]
    ctx: agents.JobContext = session._job_ctx  # type: ignore[attr-defined]

    transfer_uri = _resolve_transfer_uri(department)
    phone_number = context.userdata.phone_number

    # Find SIP participant
    participant_identity: Optional[str] = None
    if phone_number:
        participant_identity = f"sip_{phone_number}"
    else:
        for p in ctx.room.remote_participants.values():
            participant_identity = p.identity
            break

    if not participant_identity:
        return "Transfer failed: could not identify SIP participant."

    logger.info("SIP transfer: %s → %s", participant_identity, transfer_uri)
    try:
        await ctx.api.sip.transfer_sip_participant(
            api.TransferSIPParticipantRequest(
                room_name=ctx.room.name,
                participant_identity=participant_identity,
                transfer_to=transfer_uri,
                play_dialtone=False,
            )
        )
        return f"SIP transfer to {department} staff initiated."
    except Exception as exc:
        logger.error("SIP transfer failed: %s", exc)
        return f"Transfer failed: {exc}"


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

async def entrypoint(ctx: agents.JobContext):
    logger.info("Room: %s", ctx.room.name)

    phone_number: Optional[str] = None
    try:
        if ctx.job.metadata:
            phone_number = json.loads(ctx.job.metadata).get("phone_number")
    except Exception:
        pass

    state = CallState(phone_number=phone_number)

    session = AgentSession[CallState](
        stt=deepgram.STT(model="nova-3", language="multi"),
        llm=openai.LLM(model="gpt-4o-mini"),
        tts=openai.TTS(model="tts-1", voice="alloy"),
        vad=silero.VAD.load(),
        userdata=state,
    )

    # Register DTMF listener (for callers pressing keys)
    @ctx.room.on("sip_dtmf_received")
    def on_dtmf(dtmf: rtc.SipDTMF):
        logger.info("DTMF: %s (code=%s)", dtmf.digit, dtmf.code)
        state.dtmf_collected.append(dtmf.digit)

    await session.start(
        room=ctx.room,
        agent=AMDAgent(ctx),
        room_input_options=RoomInputOptions(
            noise_cancellation=noise_cancellation.BVCTelephony(),
        ),
    )

    if phone_number:
        logger.info("Dialing %s …", phone_number)
        await ctx.api.sip.create_sip_participant(
            api.CreateSIPParticipantRequest(
                room_name=ctx.room.name,
                sip_trunk_id=OUTBOUND_TRUNK_ID,
                sip_call_to=phone_number,
                participant_identity=f"sip_{phone_number}",
                wait_until_answered=True,
            )
        )
        logger.info("Call answered — AMD listening…")
    else:
        # Inbound: skip AMD, go straight to triage
        logger.info("Inbound call — skipping AMD, starting Triage.")
        session.update_agent(TriageAgent())


if __name__ == "__main__":
    agents.cli.run_app(
        agents.WorkerOptions(
            entrypoint_fnc=entrypoint,
            agent_name="all-in-one-agent",
        )
    )
