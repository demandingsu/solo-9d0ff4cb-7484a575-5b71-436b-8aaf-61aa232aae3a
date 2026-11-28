"""内存模式（KILN_DB_PATH=:memory:）回归测试。

- 同进程两套服务各自独立：容量、陶件互不可见，同号陶件可各自登记。
- 关停重开从空窑开始；一套关停不影响另一套。
- 同一套内并发入窑等价于逐笔办理；并发查窑全部成功且快照自洽。
"""

from __future__ import annotations

import concurrent.futures
import socket
import threading
import time
from contextlib import contextmanager

import httpx
import uvicorn
from fastapi.testclient import TestClient

from app.main import create_app

PIECE = {"slots": 1, "glaze": "A", "temp_min": 1180, "temp_max": 1220}


def make_client():
    return TestClient(create_app(":memory:"))


def add(client, **kwargs):
    payload = dict(PIECE)
    payload.update(kwargs)
    r = client.post("/pieces", json=payload)
    assert r.status_code == 201, r.text
    return r.json()["created"][0]


def test_two_memory_apps_are_isolated():
    with make_client() as a, make_client() as b:
        pa = add(a, code="SAME-1", slots=4, glaze="GA")
        assert a.put("/kiln/capacity", json={"capacity": 12}).status_code == 200
        assert a.post("/kiln/load", json={"piece_ids": [pa["id"]]}).status_code == 200

        # B 套看不到 A 套的容量调整与陶件
        b_kiln = b.get("/kiln").json()
        assert b_kiln["capacity"] == 30
        assert b_kiln["used_slots"] == 0
        assert b.get("/pieces").json()["registered_piece_count"] == 0

        # 同号陶件在 B 套可各自登记
        pb = add(b, code="SAME-1", slots=2, glaze="GB")
        assert b.post("/kiln/load", json={"piece_ids": [pb["id"]]}).status_code == 200

        # 各自状态互不影响
        a_kiln = a.get("/kiln").json()
        b_kiln = b.get("/kiln").json()
        assert (a_kiln["capacity"], a_kiln["used_slots"]) == (12, 5)  # 4 + 1 试片
        assert (b_kiln["capacity"], b_kiln["used_slots"]) == (30, 3)  # 2 + 1 试片
        assert a_kiln["loaded_pieces"][0]["code"] == "SAME-1"
        assert b_kiln["loaded_pieces"][0]["code"] == "SAME-1"
        assert a_kiln["loaded_pieces"][0]["glaze"] == "GA"
        assert b_kiln["loaded_pieces"][0]["glaze"] == "GB"


def test_memory_restart_starts_empty():
    app = create_app(":memory:")
    with TestClient(app) as c:
        add(c, code="X", slots=10)
        assert c.put("/kiln/capacity", json={"capacity": 20}).status_code == 200
        assert c.post("/kiln/load", json={"piece_ids": [1]}).status_code == 200
    # 关停后重开：容量恢复默认、陶件清空，从空窑开始
    with TestClient(app) as c:
        kiln = c.get("/kiln").json()
        assert kiln["capacity"] == 30
        assert kiln["loaded_piece_count"] == 0
        assert kiln["registered_piece_count"] == 0
        assert kiln["used_slots"] == 0
        assert c.get("/pieces").json()["pieces"] == []


def test_memory_shutdown_of_one_does_not_affect_peer():
    app_a = create_app(":memory:")
    app_b = create_app(":memory:")
    with TestClient(app_a) as a, TestClient(app_b) as b:
        add(b, code="B-1", slots=3)
        assert b.post("/kiln/load", json={"piece_ids": [1]}).status_code == 200
        # A 关停期间 B 照常装窑、查窑
        with TestClient(app_a) as a2:
            assert a2.get("/health").status_code == 200
        kiln = b.get("/kiln").json()
        assert kiln["loaded_piece_count"] == 1
        assert kiln["used_slots"] == 4
        add(b, code="B-2", slots=1)
        assert b.post("/kiln/load", json={"piece_ids": [2]}).status_code == 200
        assert b.get("/kiln").json()["loaded_piece_count"] == 2


@contextmanager
def running_server():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    config = uvicorn.Config(
        create_app(":memory:"),
        host="127.0.0.1",
        port=port,
        log_level="warning",
        workers=1,
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 15
    while not server.started:
        if time.time() > deadline:
            raise RuntimeError("uvicorn 启动超时")
        time.sleep(0.02)
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=15)


def seed(base, pieces):
    with httpx.Client(base_url=base, timeout=30) as c:
        r = c.post("/pieces", json={"pieces": pieces})
        assert r.status_code == 201, r.text
        return [p["id"] for p in r.json()["created"]]


def add_piece(base, **kwargs):
    payload = dict(PIECE)
    payload.update(kwargs)
    with httpx.Client(base_url=base, timeout=30) as c:
        r = c.post("/pieces", json=payload)
        assert r.status_code == 201, r.text
        return r.json()["created"][0]["id"]


def fire(base, ids):
    with httpx.Client(base_url=base, timeout=60) as c:
        r = c.post("/kiln/load", json={"piece_ids": ids})
        return r.status_code, r.json()


def test_memory_concurrent_load_matches_sequential(tmp_path):
    """内存模式并发入窑：与逐笔办理结果一致，不允许出现 500。

    容量 30，已装 10 格 + 1 试片；8 个请求各装 3 格新釉陶件（各需 4 格），
    剩余 19 格 -> 恰好 4 个成功、4 个 409，最终占用 27 格。
    """
    with running_server() as base:
        seed(base, [{"slots": 10, "glaze": "BASE", "temp_min": 1180, "temp_max": 1220}])
        assert fire(base, [1])[0] == 200
        ids = [
            add_piece(base, glaze=f"G{i}", slots=3, temp_min=1180, temp_max=1220)
            for i in range(8)
        ]
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(lambda pid: fire(base, [pid]), ids))

        codes = [code for code, _ in results]
        assert 500 not in codes, codes
        assert codes.count(200) == 4, codes
        assert codes.count(409) == 4, codes
        for code, body in results:
            if code == 409:
                assert body["error"]["code"] == "capacity_conflict"

        with httpx.Client(base_url=base, timeout=30) as c:
            state = c.get("/kiln").json()
        assert state["used_slots"] == 27
        assert state["loaded_piece_count"] == 5
        assert state["test_tile_slots"] == 5


def test_memory_concurrent_duplicate_confirm_only_one_wins():
    with running_server() as base:
        seed(base, [dict(PIECE)])
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            results = list(pool.map(lambda _: fire(base, [1]), range(6)))
        codes = [code for code, _ in results]
        assert 500 not in codes, codes
        assert codes.count(200) == 1, codes
        assert codes.count(409) == 5
        for code, body in results:
            if code == 409:
                assert body["error"]["code"] == "already_loaded"
        with httpx.Client(base_url=base, timeout=30) as c:
            assert c.get("/kiln").json()["used_slots"] == 2


def test_memory_concurrent_query_is_consistent():
    """并发查窑全部成功；已装窑况与补装建议取自同一份已提交数据。"""
    with running_server() as base:
        seed(
            base,
            [
                {"slots": 1, "glaze": f"G{i}", "temp_min": 1180, "temp_max": 1220}
                for i in range(30)
            ],
        )
        errors: list[str] = []

        def load_one(pid):
            code, _ = fire(base, [pid])
            if code == 500:
                errors.append("load 500")

        def query(_):
            with httpx.Client(base_url=base, timeout=30) as c:
                for _ in range(10):
                    r = c.get("/kiln")
                    if r.status_code != 200:
                        errors.append(f"query {r.status_code}")
                        continue
                    state = r.json()
                    if state["used_slots"] != state["piece_slots"] + state["test_tile_slots"]:
                        errors.append("used != piece + tiles")
                    if state["used_slots"] + state["remaining_slots"] != state["capacity"]:
                        errors.append("used + remaining != capacity")
                    if state["loaded_piece_count"] != len(state["loaded_pieces"]):
                        errors.append("count mismatch")
                    if state["recommendation"]["resulting_used_slots"] > state["capacity"]:
                        errors.append("recommendation over capacity")

        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as pool:
            futures = [pool.submit(load_one, i) for i in range(1, 31)]
            futures += [pool.submit(query, i) for i in range(5)]
            for f in futures:
                f.result()
        assert not errors, errors


def test_two_memory_servers_side_by_side():
    """两套内存服务同进程并开：装窑与查窑交错进行，互不可见、互不阻塞。"""
    with running_server() as base_a, running_server() as base_b:
        ida = add_piece(base_a, code="DUP", slots=6, glaze="GA")
        idb = add_piece(base_b, code="DUP", slots=2, glaze="GB")
        assert fire(base_a, [ida])[0] == 200
        # A 已装窑，B 仍为空窑；B 的查窑不受 A 影响
        with httpx.Client(base_url=base_b, timeout=30) as c:
            state_b = c.get("/kiln").json()
        assert state_b["loaded_piece_count"] == 0
        assert state_b["registered_piece_count"] == 1
        assert fire(base_b, [idb])[0] == 200
        with httpx.Client(base_url=base_a, timeout=30) as c:
            state_a = c.get("/kiln").json()
        with httpx.Client(base_url=base_b, timeout=30) as c:
            state_b = c.get("/kiln").json()
        assert state_a["used_slots"] == 7  # 6 + 1 试片
        assert state_b["used_slots"] == 3  # 2 + 1 试片
        assert state_a["loaded_pieces"][0]["id"] == ida
        assert state_b["loaded_pieces"][0]["id"] == idb
