from typing import Any

import httpx
import respx

from voice_agent.conversation import instructions as say
from voice_agent.conversation.confirmation import NOT_CONFIRMED, READ_BACK_NOT_HEARD
from voice_agent.conversation.ticket_tools import create_ticket
from voice_agent.conversation.tools import record_caller_answer
from voice_agent.crm.hubspot_client import HubSpotContact

READ_BACK = (
    "I'll open a P2 billing ticket about a duplicate charge on invoice 4412. Shall I open it?"
)


async def propose_billing_ticket(call_context: Any) -> None:
    call_context.userdata.call.contact = HubSpotContact(id="7", first_name="Sara")
    call_context.caller_says("I was charged twice for invoice 4412, please open a ticket.")
    await create_ticket(
        call_context,
        category="billing",
        priority="P2",
        subject="Duplicate charge on invoice 4412",
        description="Charged twice for invoice 4412.",
        spoken_subject="a duplicate charge on invoice 4412",
    )


def caller_talks_over_the_read_back(call_context: Any, words: str) -> None:
    call_context.session.speeches[-1].interrupted = True
    call_context.caller_says(words)


async def test_okay_spoken_over_the_read_back_saves_nothing_and_it_is_read_again(
    call_context: Any, hubspot_api: respx.MockRouter
) -> None:
    tickets = hubspot_api.post("/crm/v3/objects/tickets")
    await propose_billing_ticket(call_context)
    caller_talks_over_the_read_back(call_context, "Okay.")

    reply = await record_caller_answer(call_context)

    assert reply is None
    assert not tickets.called
    assert call_context.session.spoken == [READ_BACK, READ_BACK]
    assert call_context.userdata.call.pending_write is not None


async def test_yes_after_the_second_read_back_played_in_full_saves_the_ticket(
    call_context: Any, hubspot_api: respx.MockRouter
) -> None:
    tickets = hubspot_api.post("/crm/v3/objects/tickets").mock(
        return_value=httpx.Response(201, json={"id": "444586958010"})
    )
    await propose_billing_ticket(call_context)
    caller_talks_over_the_read_back(call_context, "Okay.")
    await record_caller_answer(call_context)
    assert not tickets.called
    call_context.caller_says("Yes.")

    reply = await record_caller_answer(call_context)

    assert tickets.call_count == 1
    assert reply == say.TICKET_CREATED.format(ending="8010")
    assert call_context.session.spoken == [READ_BACK, READ_BACK]
    assert call_context.userdata.call.pending_write is None


async def test_yes_spoken_over_the_second_read_back_drops_the_request_without_a_third(
    call_context: Any, hubspot_api: respx.MockRouter
) -> None:
    tickets = hubspot_api.post("/crm/v3/objects/tickets")
    await propose_billing_ticket(call_context)
    caller_talks_over_the_read_back(call_context, "Okay.")
    await record_caller_answer(call_context)
    caller_talks_over_the_read_back(call_context, "Yes.")

    reply = await record_caller_answer(call_context)

    assert reply == READ_BACK_NOT_HEARD
    assert not tickets.called
    assert call_context.session.spoken == [READ_BACK, READ_BACK]
    assert call_context.userdata.call.pending_write is None


async def test_no_wait_spoken_over_the_read_back_declines_without_a_second_read_back(
    call_context: Any, hubspot_api: respx.MockRouter
) -> None:
    tickets = hubspot_api.post("/crm/v3/objects/tickets")
    await propose_billing_ticket(call_context)
    caller_talks_over_the_read_back(call_context, "No, wait.")

    assert await record_caller_answer(call_context) == NOT_CONFIRMED
    assert not tickets.called
    assert call_context.session.spoken == [READ_BACK]
    assert call_context.userdata.call.pending_write is None


async def test_uninterrupted_read_back_is_saved_on_the_first_yes(
    call_context: Any, hubspot_api: respx.MockRouter
) -> None:
    tickets = hubspot_api.post("/crm/v3/objects/tickets").mock(
        return_value=httpx.Response(201, json={"id": "444586958010"})
    )
    await propose_billing_ticket(call_context)
    call_context.caller_says("Okay.")

    reply = await record_caller_answer(call_context)

    assert tickets.call_count == 1
    assert reply == say.TICKET_CREATED.format(ending="8010")
    assert call_context.session.spoken == [READ_BACK]
