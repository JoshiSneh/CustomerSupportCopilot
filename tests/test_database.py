from src.core.database import Database

def test_conversation_messages_and_preferences_persist(tmp_path):
    database = Database(tmp_path / "app.sqlite3")
    database.initialize()
    conversation = database.create_conversation("staff-1", "Interface issue")
    database.save_message(conversation["id"], "user", "The port is down.")
    database.set_preference("staff-1", "step by step")
    loaded = database.get_conversation(conversation["id"], "staff-1")
    assert loaded is not None
    assert loaded["messages"][0]["content"] == "The port is down."
    assert database.get_preference("staff-1") == "step by step"

def test_mock_ticket_update_is_idempotent(tmp_path):
    database = Database(tmp_path / "app.sqlite3")
    database.initialize()
    first = database.apply_mock_ticket_update("thread-1", "T-1", "Customer will retest.")
    second = database.apply_mock_ticket_update("thread-1", "T-1", "Customer will retest.")
    assert first == second
    assert len(database.list_mock_ticket_updates("thread-1")) == 1

def test_conversation_is_scoped_to_staff_id(tmp_path):
    database = Database(tmp_path / "app.sqlite3")
    database.initialize()
    conversation = database.create_conversation("staff-1")
    assert database.conversation_belongs_to(conversation["id"], "staff-1")
    assert not database.conversation_belongs_to(conversation["id"], "staff-2")


def test_approval_actions_are_visible_and_close_after_resolution(tmp_path):
    database = Database(tmp_path / "app.sqlite3")
    database.initialize()
    conversation = database.create_conversation("staff-1")
    actions = [{"name": "apply_ticket_update", "args": {"ticket_id": "T-1", "update_text": "Retest"}}]
    approval_id = database.create_pending_approval(conversation["id"], actions)
    database.save_message(conversation["id"], "assistant", "Review this action.",
                          status="awaiting_approval", approval_id=approval_id)
    database.resolve_approval(approval_id, "approved")
    loaded = database.get_conversation(conversation["id"], "staff-1")
    approval_message = loaded["messages"][0]
    assert approval_message["status"] == "approved"
    assert approval_message["approval_actions"] == actions
