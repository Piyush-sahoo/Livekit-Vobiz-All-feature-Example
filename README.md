# 05 — All-in-One Agent

Combines every pattern from examples 01–04 into a single **end-to-end production-ready call flow**.

---

## Full Call Flow

```
Outbound call placed
         ↓
┌─────────────────────────────────────────────────────┐
│  AMDAgent (silent)                                  │
│  Listens for first speech → classifies HUMAN/MACHINE│
└──────────────┬──────────────────────────────────────┘
               │ HUMAN                      MACHINE
               ▼                               ▼
┌──────────────────────────┐      ┌────────────────────────┐
│  TriageAgent             │      │  VoicemailAgent         │
│  Collects name + intent  │      │  Plays message → hangs  │
│  Routes to specialist    │      └────────────────────────┘
└──────────────┬───────────┘
    ┌──────────┼──────────┐
    ▼          ▼          ▼
Sales       Billing    Support
Agent       Agent      Agent
    │          │          │
    └──────────┴──────────┘
               │ Any agent can:
               ├── SIP transfer to real staff
               └── Return to Triage for re-routing

DTMF key presses handled throughout (IVR navigation)
```

---

## What's Included

| Feature | Example it comes from |
|---------|----------------------|
| AMD — human vs machine detection | 04 |
| Multi-agent handoff (Triage → Specialist) | 03 |
| SIP cold-transfer to real staff | 01 |
| DTMF reception (caller key presses) | 02 |
| DTMF sending (navigate upstream IVR) | 02 |
| Voicemail path | 04 |
| Session state across agent boundaries | 03 |
| Inbound call fallback | 01 |

---

## Environment Variables

```bash
# LiveKit Cloud
LIVEKIT_URL=wss://your-project.livekit.cloud
LIVEKIT_API_KEY=APIxxxxxxxxxx
LIVEKIT_API_SECRET=xxxxxxxxxxxxxxxxxxxxxxxxxx

# OpenAI
OPENAI_API_KEY=sk-xxxx

# Deepgram
DEEPGRAM_API_KEY=xxxx

# Vobiz SIP
VOBIZ_SIP_DOMAIN=xxxx.sip.vobiz.ai
OUTBOUND_TRUNK_ID=ST_xxxxxxxxxxxx

# Transfer destinations (for SIP transfer to real staff)
TRANSFER_SALES=+15550001111
TRANSFER_BILLING=+15550002222
TRANSFER_SUPPORT=+15550003333

# AMD
AMD_SILENCE_TIMEOUT=4.0
VOICEMAIL_MESSAGE=Hello, this is Vobiz calling. Please call us back. Thank you.
```

---

## Setup

```bash
source ".venv/bin/activate"
cd 05-all-in-one-agent
```

---

## Running

### Step 1 — Start the agent worker

```bash
python agent.py start
```

```
INFO  registered worker  agent_name=all-in-one-agent
```

### Step 2 — Place an outbound call

```bash
python ../make_call.py --to +91XXXXXXXXXX --agent all-in-one-agent
```

### Step 3 — Inbound call (no phone number needed)

For inbound, just start the worker — it skips AMD and starts `TriageAgent` directly:
```
INFO  Inbound call — skipping AMD, starting Triage.
```

---

## Test Scenarios

### Scenario 1 — Normal outbound, human answers
1. Pick up the call
2. AMD detects HUMAN → hands to TriageAgent
3. Say your name when asked
4. Say "I have a billing question"
5. BillingAgent takes over, asks for account ID
6. Say "I need support too"
7. BillingAgent hands back to Triage → SupportAgent

### Scenario 2 — Voicemail
1. Let the call go to voicemail
2. AMD detects MACHINE → VoicemailAgent plays message → hangs up

### Scenario 3 — DTMF navigation
1. Pick up the call
2. After TriageAgent greets you, press dialpad keys
3. Each keypress fires `sip_dtmf_received` and logs `DTMF: 1 (code=1)`

### Scenario 4 — Transfer to real staff
1. Say "I want to speak to a real person in sales"
2. SalesAgent calls `sip_transfer_to_staff()`
3. Your call is SIP-transferred to `TRANSFER_SALES`

---

## Session State

```python
@dataclass
class CallState:
    phone_number: Optional[str] = None
    caller_name: Optional[str] = None
    intent: Optional[str] = None           # sales / billing / support
    account_id: Optional[str] = None
    amd_result: Optional[str] = None       # "HUMAN" | "MACHINE"
    handoff_count: int = 0
    dtmf_collected: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
```

Every agent and tool has access to this via `RunContext[CallState]`.

---

## Code Structure

```
agent.py
├── CallState dataclass
├── SalesAgent
├── BillingAgent
├── SupportAgent
├── TriageAgent
│     ├── record_name()
│     ├── send_dtmf()
│     ├── transfer_to_sales()
│     ├── transfer_to_billing()
│     ├── transfer_to_support()
│     └── sip_transfer_to_staff()
├── VoicemailAgent
├── AMDAgent
│     ├── _detect()          — waits for first speech
│     ├── _classify_and_route() — LLM classifies HUMAN/MACHINE
│     └── _route()           — session.update_agent()
├── _do_sip_transfer()        — shared helper for SIP REFER
└── entrypoint()
      ├── AMD for outbound
      └── TriageAgent direct for inbound
```

---

## Customising

**Skip AMD for inbound calls:**
Already handled — if `phone_number` is not in job metadata, AMD is skipped and `TriageAgent` starts directly.

**Add a new specialist:**
Follow the same pattern as `SalesAgent` — implement `on_enter()`, tools, and a `handoff_to_triage()` back-door. Add a `transfer_to_X()` tool in `TriageAgent`.

**Tune AMD aggressiveness:**
```bash
AMD_SILENCE_TIMEOUT=2.0   # faster detection
```

---

## Expected Logs

```
INFO  AMD: listening for first speech (timeout=4.0s)…
INFO  AMD result: HUMAN
INFO  AMD → human path
INFO  Caller name: Rahul
INFO  Handoff: TriageAgent → BillingAgent
INFO  Account ID recorded: ACC-99123
INFO  SIP transfer: sip_918939894913 → sip:+15550002222@xxxx.sip.vobiz.ai
```

---

## Docs

- [Agent Handoffs](https://docs.livekit.io/agents/logic/agents-handoffs/)
- [SIP Transfers](https://docs.livekit.io/telephony/features/transfers/cold/)
- [DTMF](https://docs.livekit.io/telephony/features/dtmf/)
