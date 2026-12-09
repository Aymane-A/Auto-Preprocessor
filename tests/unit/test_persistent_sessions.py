import time
from concurrent.futures import ThreadPoolExecutor

from api_server import Session, SessionStore


def test_session_store_recovers_reservation_and_atomically_claims_evaluation(tmp_path):
    root = tmp_path / "store"
    session_folder = root / "session-a"
    session_folder.mkdir(parents=True)
    dataset = session_folder / "dataset.csv"
    dataset.write_text("x,target\n1,0\n", encoding="utf-8")
    reservation = {"dataset_fingerprint": "a" * 64, "development_positions": [0],
                   "final_test_positions": [1], "protocol_fingerprint": "b" * 64}
    session = Session(session_folder, dataset, "dataset.csv", time.monotonic() + 300,
                      "a" * 64, "target", "classification", True,
                      final_reservation=reservation, final_protocol={"split": "row"}, protected=True)
    first = SessionStore(root, 300)
    first.persist("session-a", session)

    restarted = SessionStore(root, 300)
    recovered = restarted.restore("session-a")

    assert recovered is not None
    assert recovered.final_reservation == reservation
    assert recovered.dataset_fingerprint == "a" * 64
    assert restarted.claim_final_evaluation("session-a", recovered)
    assert not restarted.claim_final_evaluation("session-a", recovered)
    assert restarted.restore("session-a").evaluation_status == "IN_PROGRESS"


def test_concurrent_claim_has_exactly_one_winner(tmp_path):
    root = tmp_path / "concurrent-store"
    store = SessionStore(root, 300)
    folder = root / "session-b"
    folder.mkdir()
    dataset = folder / "dataset.csv"
    dataset.write_text("x\n1\n", encoding="utf-8")
    session = Session(folder, dataset, "dataset.csv", time.monotonic() + 300)
    store.persist("session-b", session)

    def claim():
        return SessionStore(root, 300).claim_final_evaluation("session-b", session)

    with ThreadPoolExecutor(max_workers=8) as pool:
        outcomes = list(pool.map(lambda _: claim(), range(8)))

    assert outcomes.count(True) == 1
