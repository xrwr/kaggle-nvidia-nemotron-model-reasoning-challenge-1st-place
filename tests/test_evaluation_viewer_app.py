from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from starlette.requests import Request

import app.evaluation_viewer as evaluation_viewer
from app.evaluation_viewer import app
from nvidia_nemotron_model_reasoning_challenge.tokenizer_count import DEFAULT_NEMOTRON_TOKENIZER


@pytest.fixture(autouse=True)
def _stub_viewer_token_counter(monkeypatch) -> None:
    monkeypatch.setattr(
        "app.evaluation_viewer.count_text_tokens",
        lambda text: len(str(text).split()),
        raising=False,
    )


def test_index_renders_problem_table_without_solver_summary_section(tmp_path: Path) -> None:
    data_root, problem_path, outputs_root = _prepare_fixture_files(tmp_path)
    client = TestClient(app)

    response = client.get(
        "/",
        params={
            "data_root": str(data_root),
            "problem_file": str(problem_path),
            "result_roots": str(outputs_root),
        },
    )

    assert response.status_code == 200
    assert "NVIDIA Nemotron Reasoning Challenge Viewer" in response.text
    assert "solver_a" in response.text
    assert "0001" in response.text
    assert 'class="overview-section"' in response.text
    assert 'class="problem-grid"' in response.text
    assert "Solver Summary" not in response.text


def test_index_uses_single_result_selector_and_hides_warning_panel(tmp_path: Path) -> None:
    data_root, problem_path, outputs_root = _prepare_fixture_files(tmp_path)
    client = TestClient(app)

    response = client.get(
        "/",
        params={
            "data_root": str(data_root),
            "problem_file": str(problem_path),
            "result_roots": str(outputs_root),
        },
    )

    assert response.status_code == 200
    assert 'id="result_dir"' in response.text
    assert 'name="result_dir"' in response.text
    assert 'type="checkbox" name="result_files"' not in response.text
    assert "Load Warnings" not in response.text
    assert "results.csv" not in response.text
    assert "001_solver_a" in response.text
    assert "002_solver_b" in response.text


def test_index_hides_root_path_controls_but_keeps_hidden_values(tmp_path: Path) -> None:
    data_root, problem_path, outputs_root = _prepare_fixture_files(tmp_path)
    client = TestClient(app)

    response = client.get(
        "/",
        params={
            "data_root": str(data_root),
            "problem_file": str(problem_path),
            "result_roots": str(outputs_root),
        },
    )

    assert response.status_code == 200
    assert '<label for="data_root">' not in response.text
    assert '<label for="result_roots">' not in response.text
    assert 'textarea id="result_roots"' not in response.text
    assert 'type="hidden" name="data_root"' in response.text
    assert 'type="hidden" name="result_roots"' in response.text


def test_index_defaults_to_grid_view_mode_and_shows_analyze_toggle(tmp_path: Path) -> None:
    data_root, problem_path, outputs_root, result_dir = _prepare_analyze_fixture_files(tmp_path)
    client = TestClient(app)

    response = client.get(
        "/",
        params={
            "data_root": str(data_root),
            "problem_file": str(problem_path),
            "result_roots": str(outputs_root),
            "result_dir": str(result_dir),
        },
    )

    assert response.status_code == 200
    assert 'id="view_mode"' not in response.text
    assert 'class="view-mode-toggle"' in response.text
    assert 'class="view-mode-link active"' in response.text
    assert ">Grid<" in response.text
    assert ">Analyze<" in response.text
    assert ">Corpus<" in response.text
    assert ">Tokenizer<" in response.text
    assert "view_mode=analyze" in response.text
    assert 'view_mode=corpus' in response.text
    assert "view_mode=tokenizer" in response.text
    assert 'class="view-mode-link disabled"' in response.text
    assert 'class="problem-grid"' in response.text
    assert 'class="analyze-table"' not in response.text


def test_index_uses_relative_navigation_paths_for_path_prefix_proxy(tmp_path: Path) -> None:
    data_root, problem_path, outputs_root, result_dir = _prepare_analyze_fixture_files(tmp_path)
    client = TestClient(app, root_path="/viewer")

    response = client.get(
        "/",
        params={
            "data_root": str(data_root),
            "problem_file": str(problem_path),
            "result_roots": str(outputs_root),
            "result_dir": str(result_dir),
            "view_mode": "tokenizer",
        },
    )

    assert response.status_code == 200
    assert 'href="/?view_mode=trace' not in response.text
    assert 'href="/?data_root=' not in response.text
    assert '"view_path": "/"' not in response.text
    assert '"detail_path": "/problem-detail"' not in response.text
    assert 'data-tokenize-path="/tokenize"' not in response.text
    assert 'href="?data_root=' in response.text
    assert '"detail_path": "problem-detail"' in response.text
    assert 'data-tokenize-path="tokenize"' in response.text
    assert "function resolveAppEndpointCandidates(path)" in response.text
    assert "fetchAppEndpoint(detailUrl" in response.text
    assert "fetchAppEndpoint(tokenizePath" in response.text
    assert "fetchAppEndpoint(traceTokenizePath" in response.text
    assert "payload.display_tokens || payload.tokens" in response.text
    assert "fetch(resolveAppEndpoint" not in response.text
    assert "fetch(detailUrl" not in response.text


def test_index_renders_tokenizer_tab(tmp_path: Path) -> None:
    data_root, problem_path, outputs_root, result_dir = _prepare_analyze_fixture_files(tmp_path)
    client = TestClient(app)

    response = client.get(
        "/",
        params={
            "data_root": str(data_root),
            "problem_file": str(problem_path),
            "result_roots": str(outputs_root),
            "result_dir": str(result_dir),
            "view_mode": "tokenizer",
        },
    )

    assert response.status_code == 200
    assert ">Tokenizer<" in response.text
    assert 'class="workspace-link active"' in response.text
    assert "<h2>Evaluation Run</h2>" not in response.text
    assert 'id="tokenizer-panel"' in response.text
    assert 'id="tokenizer-input"' in response.text
    assert 'id="tokenizer-result-panel"' in response.text
    assert 'id="tokenizer-preview"' in response.text
    assert 'id="tokenizer-token-list"' not in response.text
    assert 'data-tokenize-path="tokenize"' in response.text
    assert DEFAULT_NEMOTRON_TOKENIZER in response.text
    assert "Context 7680" in response.text
    assert 'class="problem-grid"' not in response.text
    assert 'class="analyze-table"' not in response.text
    assert 'class="corpus-table"' not in response.text


def test_index_renders_trace_tab_with_trace_list_and_detail(tmp_path: Path, monkeypatch) -> None:
    data_root, problem_path, outputs_root, result_dir = _prepare_analyze_fixture_files(tmp_path)
    _prepare_trace_fixture_files(tmp_path)
    monkeypatch.setattr(evaluation_viewer, "REPO_ROOT", tmp_path)
    client = TestClient(app)

    response = client.get(
        "/",
        params={
            "data_root": str(data_root),
            "problem_file": str(problem_path),
            "result_roots": str(outputs_root),
            "result_dir": str(result_dir),
            "view_mode": "trace",
        },
    )

    assert response.status_code == 200
    assert ">Trace Library<" in response.text
    assert 'class="workspace-link active"' in response.text
    assert "<h2>Evaluation Run</h2>" not in response.text
    assert 'id="trace-current-select"' in response.text
    assert 'id="trace-diff-select"' in response.text
    assert 'class="trace-table"' not in response.text
    assert 'id="trace-detail-panel"' in response.text
    assert ">Prompt<" in response.text
    assert ">Trace<" in response.text
    assert "shared prompt line" in response.text
    assert "shared trace line" in response.text
    assert "trace only in b" in response.text
    assert "sample_id: trace_b" not in response.text
    assert "Current を基準に表示し、Base との差分を同じ 1-pane に重ねて表示します。" not in response.text
    assert 'class="analyze-table"' not in response.text
    assert 'class="corpus-table"' not in response.text
    assert 'id="tokenizer-panel"' not in response.text


def test_index_trace_tab_no_diff_prepares_tokenized_trace_view(tmp_path: Path, monkeypatch) -> None:
    data_root, problem_path, outputs_root, result_dir = _prepare_analyze_fixture_files(tmp_path)
    _prepare_trace_fixture_files(tmp_path)
    monkeypatch.setattr(evaluation_viewer, "REPO_ROOT", tmp_path)
    client = TestClient(app)

    response = client.get(
        "/",
        params={
            "data_root": str(data_root),
            "problem_file": str(problem_path),
            "result_roots": str(outputs_root),
            "result_dir": str(result_dir),
            "view_mode": "trace",
            "trace_id": "2026-04-24-01-demo-trace-a",
        },
    )

    assert response.status_code == 200
    assert 'id="trace-tokenizer-panel"' in response.text
    assert 'id="trace-token-count"' in response.text
    assert 'id="trace-token-preview"' in response.text
    assert 'id="trace-token-text"' in response.text
    assert "shared trace line 00" in response.text
    assert "trace only in a" in response.text
    assert 'class="trace-detail-content trace-token-source"' not in response.text
    assert 'class="trace-diff-panel"' not in response.text


def test_index_trace_tab_adds_copy_buttons_to_prompt_and_trace(tmp_path: Path, monkeypatch) -> None:
    data_root, problem_path, outputs_root, result_dir = _prepare_analyze_fixture_files(tmp_path)
    _prepare_trace_fixture_files(tmp_path)
    monkeypatch.setattr(evaluation_viewer, "REPO_ROOT", tmp_path)
    client = TestClient(app)

    response = client.get(
        "/",
        params={
            "data_root": str(data_root),
            "problem_file": str(problem_path),
            "result_roots": str(outputs_root),
            "result_dir": str(result_dir),
            "view_mode": "trace",
            "trace_id": "2026-04-24-01-demo-trace-a",
        },
    )

    assert response.status_code == 200
    assert 'data-copy-target="trace-prompt-copy"' in response.text
    assert 'data-copy-target="trace-trace-copy"' in response.text
    assert 'data-copy-label="Trace Prompt"' in response.text
    assert 'data-copy-label="Trace"' in response.text
    assert 'id="trace-prompt-copy"' in response.text
    assert 'id="trace-trace-copy"' in response.text
    assert "navigator.clipboard.writeText" in response.text


def test_index_trace_tab_shows_empty_state_when_docs_trace_is_missing(tmp_path: Path, monkeypatch) -> None:
    data_root, problem_path, outputs_root, result_dir = _prepare_analyze_fixture_files(tmp_path)
    monkeypatch.setattr(evaluation_viewer, "REPO_ROOT", tmp_path)
    client = TestClient(app)

    response = client.get(
        "/",
        params={
            "data_root": str(data_root),
            "problem_file": str(problem_path),
            "result_roots": str(outputs_root),
            "result_dir": str(result_dir),
            "view_mode": "trace",
        },
    )

    assert response.status_code == 200
    assert ">Trace Library<" in response.text
    assert "No traces found under docs/trace." in response.text
    assert 'class="trace-table"' not in response.text
    assert 'id="trace-detail-panel"' in response.text


def test_index_trace_tab_renders_single_pane_unified_diff_for_two_selected_traces(
    tmp_path: Path, monkeypatch
) -> None:
    data_root, problem_path, outputs_root, result_dir = _prepare_analyze_fixture_files(tmp_path)
    _prepare_trace_fixture_files(tmp_path)
    monkeypatch.setattr(evaluation_viewer, "REPO_ROOT", tmp_path)
    client = TestClient(app)

    response = client.get(
        "/",
        params={
            "data_root": str(data_root),
            "problem_file": str(problem_path),
            "result_roots": str(outputs_root),
            "result_dir": str(result_dir),
            "view_mode": "trace",
            "trace_id": "2026-04-24-01-demo-trace-a",
            "diff_trace_id": "2026-04-24-02-demo-trace-b",
        },
    )

    assert response.status_code == 200
    assert 'class="trace-diff-panel"' in response.text
    assert ">Prompt<" in response.text
    assert "shared prompt line" in response.text
    assert "sample_id: trace_a" not in response.text
    assert ">Trace Diff<" in response.text
    assert '<div class="trace-detail-label">Trace</div>' not in response.text
    assert "shared trace line 00" in response.text
    assert "shared trace line 09" in response.text
    assert "--- 2026-04-24-02-demo-trace-b" not in response.text
    assert "+++ 2026-04-24-01-demo-trace-a" not in response.text
    assert "@@ -" not in response.text
    assert 'class="trace-diff-line remove"' in response.text
    assert 'class="trace-diff-line add"' in response.text
    assert "-trace only in b" in response.text
    assert "+trace only in a" in response.text
    assert "shared trace line" in response.text
    assert 'data-copy-target="trace-prompt-copy"' in response.text
    assert 'data-copy-target="trace-diff-copy"' in response.text
    assert 'data-copy-label="Trace Diff"' in response.text
    assert 'id="trace-diff-copy"' in response.text
    assert 'class="trace-diff-side-by-side"' not in response.text


def test_tokenize_endpoint_returns_token_rows(monkeypatch) -> None:
    def fake_tokenize_text(text: str) -> dict[str, object]:
        assert text == "ab"
        return {
            "model_name": DEFAULT_NEMOTRON_TOKENIZER,
            "token_count": 2,
            "character_count": 2,
            "context_limit": 7680,
            "context_usage_ratio": 2 / 7680,
            "tokens": [
                {"index": 0, "token_id": 101, "text": "a"},
                {"index": 1, "token_id": 202, "text": "b"},
            ],
        }

    monkeypatch.setattr("app.evaluation_viewer.tokenize_text", fake_tokenize_text, raising=False)
    client = TestClient(app)

    response = client.post("/tokenize", json={"text": "ab"})

    assert response.status_code == 200
    payload = response.json()
    assert payload["token_count"] == 2
    assert payload["character_count"] == 2
    assert payload["tokens"] == [
        {"index": 0, "token_id": 101, "text": "a"},
        {"index": 1, "token_id": 202, "text": "b"},
    ]


def test_index_grid_view_renders_equation_transformation_group_after_rename(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    data_root.mkdir()
    problem_path = data_root / "train.csv"
    outputs_root = tmp_path / "outputs"
    outputs_root.mkdir()
    eval_root = outputs_root / "eval"
    eval_root.mkdir()

    problem_path.write_text(
        (
            "id,prompt,answer\n"
            "0001,\"In Alice's Wonderland, a secret set of transformation rules is applied to equations. "
            "Below are a few examples: 12+34 = 64. Now, determine the result for: 11+22\",33\n"
        ),
        encoding="utf-8",
    )

    result_dir = eval_root / "026_equation_transformation"
    result_dir.mkdir()
    (result_dir / "results.jsonl").write_text(
        json.dumps(
            {
                "id": "0001",
                "solver": "026_equation_transformation",
                "prediction": "33",
                "raw_output": "\\boxed{33}",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (result_dir / "metadata.json").write_text(
        json.dumps({"problem_file": "train.csv"}) + "\n",
        encoding="utf-8",
    )

    client = TestClient(app)
    response = client.get(
        "/",
        params={
            "data_root": str(data_root),
            "problem_file": str(problem_path),
            "result_roots": str(outputs_root),
            "result_dir": str(result_dir),
            "view_mode": "grid",
        },
    )

    assert response.status_code == 200
    assert "Equation Transformation" in response.text
    assert response.text.count('class="problem-box') == 1


def test_index_grid_view_groups_equation_transformation_by_subtype(tmp_path: Path) -> None:
    data_root, problem_path, outputs_root, result_dir = _prepare_equation_transformation_subtype_fixture_files(tmp_path)
    client = TestClient(app)

    response = client.get(
        "/",
        params={
            "data_root": str(data_root),
            "problem_file": str(problem_path),
            "result_roots": str(outputs_root),
            "result_dir": str(result_dir),
            "view_mode": "grid",
        },
    )

    assert response.status_code == 200
    assert "Equation Transformation" in response.text
    assert "Numeric Guess" in response.text
    assert "Numeric Deduce" in response.text
    assert "Pure Symbol Guess" in response.text
    assert "Pure Symbol Deduce" in response.text


def test_index_marks_active_view_mode_link_and_uses_clear_active_style(tmp_path: Path) -> None:
    data_root, problem_path, outputs_root, result_dir = _prepare_analyze_fixture_files(tmp_path)
    client = TestClient(app)

    grid_response = client.get(
        "/",
        params={
            "data_root": str(data_root),
            "problem_file": str(problem_path),
            "result_roots": str(outputs_root),
            "result_dir": str(result_dir),
            "view_mode": "grid",
        },
    )
    analyze_response = client.get(
        "/",
        params={
            "data_root": str(data_root),
            "problem_file": str(problem_path),
            "result_roots": str(outputs_root),
            "result_dir": str(result_dir),
            "view_mode": "analyze",
        },
    )

    assert grid_response.status_code == 200
    assert 'class="view-mode-link active"' in grid_response.text
    assert 'background: #0f172a;' in grid_response.text
    assert 'color: #f8fafc;' in grid_response.text
    assert grid_response.text.index('class="view-mode-link active"') < grid_response.text.index(">Grid<")

    assert analyze_response.status_code == 200
    assert analyze_response.text.count('class="view-mode-link active"') == 1
    assert analyze_response.text.index(">Analyze<") > analyze_response.text.index('class="view-mode-link active"')


def test_index_keeps_view_mode_toggle_in_header_when_analyze_controls_are_visible(tmp_path: Path) -> None:
    data_root, problem_path, outputs_root, result_dir = _prepare_analyze_fixture_files(tmp_path)
    client = TestClient(app)

    response = client.get(
        "/",
        params={
            "data_root": str(data_root),
            "problem_file": str(problem_path),
            "result_roots": str(outputs_root),
            "result_dir": str(result_dir),
            "view_mode": "analyze",
        },
    )

    assert response.status_code == 200
    assert 'class="overview-header-actions"' in response.text
    assert 'class="overview-secondary-controls"' in response.text
    assert response.text.index('class="overview-header-actions"') < response.text.index('class="overview-secondary-controls"')


def test_index_centers_problems_title_while_keeping_view_mode_toggle_on_the_right(tmp_path: Path) -> None:
    data_root, problem_path, outputs_root, result_dir = _prepare_analyze_fixture_files(tmp_path)
    client = TestClient(app)

    response = client.get(
        "/",
        params={
            "data_root": str(data_root),
            "problem_file": str(problem_path),
            "result_roots": str(outputs_root),
            "result_dir": str(result_dir),
        },
    )

    assert response.status_code == 200
    assert "grid-template-columns: 1fr auto 1fr;" in response.text
    assert 'class="overview-header-spacer"' in response.text
    assert "text-align: center;" in response.text
    assert "justify-self: end;" in response.text


def test_index_keeps_only_result_dir_visible_in_input_settings(tmp_path: Path) -> None:
    data_root, problem_path, outputs_root, result_dir = _prepare_analyze_fixture_files(tmp_path)
    client = TestClient(app)

    response = client.get(
        "/",
        params={
            "data_root": str(data_root),
            "problem_file": str(problem_path),
            "result_roots": str(outputs_root),
            "result_dir": str(result_dir),
            "view_mode": "analyze",
            "analyze_focus": "best",
            "page": "2",
        },
    )

    assert response.status_code == 200
    assert '<label for="result_dir">' in response.text
    assert '<label for="query">' not in response.text
    assert '<label for="status">' not in response.text
    assert 'id="query"' not in response.text
    assert 'id="status"' not in response.text
    assert 'type="hidden" name="query"' in response.text
    assert 'type="hidden" name="status"' in response.text
    assert 'type="hidden" name="view_mode"' in response.text
    assert 'type="hidden" name="analyze_focus"' in response.text
    assert 'type="hidden" name="page"' in response.text
    assert 'type="hidden" name="analyze_limit"' not in response.text


def test_index_auto_submits_run_directory_change_without_update_button(tmp_path: Path) -> None:
    data_root, problem_path, outputs_root, result_dir = _prepare_analyze_fixture_files(tmp_path)
    client = TestClient(app)

    response = client.get(
        "/",
        params={
            "data_root": str(data_root),
            "problem_file": str(problem_path),
            "result_roots": str(outputs_root),
            "result_dir": str(result_dir),
        },
    )

    assert response.status_code == 200
    assert 'id="result_dir"' in response.text
    assert 'onchange="this.form.submit()"' in response.text
    assert '<button type="submit">' not in response.text


def test_index_renders_analyze_table_with_selected_problem_row(tmp_path: Path) -> None:
    data_root, problem_path, outputs_root, result_dir = _prepare_analyze_fixture_files(tmp_path)
    client = TestClient(app)

    response = client.get(
        "/",
        params={
            "data_root": str(data_root),
            "problem_file": str(problem_path),
            "result_roots": str(outputs_root),
            "result_dir": str(result_dir),
            "view_mode": "analyze",
            "problem_id": "0002",
        },
    )

    assert response.status_code == 200
    assert 'class="problem-grid"' not in response.text
    assert 'class="analyze-table"' in response.text
    assert ">GT<" in response.text
    assert ">Pred<" in response.text
    assert ">Min Logprob<" in response.text
    assert ">Avg Logprob<" not in response.text
    assert ">Worst Token<" in response.text
    assert ">Preview<" not in response.text
    assert 'class="analyze-row selected"' in response.text
    assert 'data-problem-id="0002"' in response.text
    assert 'class="prompt-preview"' in response.text
    assert "In Alice&#39;s Wonderland a secret unit conversion is applied to measurements." in response.text


def test_index_includes_mobile_layout_rules_for_iphone_width(tmp_path: Path) -> None:
    data_root, problem_path, outputs_root, result_dir = _prepare_analyze_fixture_files(tmp_path)
    client = TestClient(app)

    response = client.get(
        "/",
        params={
            "data_root": str(data_root),
            "problem_file": str(problem_path),
            "result_roots": str(outputs_root),
            "result_dir": str(result_dir),
            "view_mode": "analyze",
        },
    )

    assert response.status_code == 200
    assert "@media (max-width: 600px)" in response.text
    assert "env(safe-area-inset-left)" in response.text
    assert ".analyze-table thead" in response.text
    assert ".corpus-table thead" in response.text
    assert 'data-label="Output Tokens"' in response.text
    assert 'data-label="Worst Token"' in response.text
    assert "overflow-x: hidden;" in response.text
    assert ".container {" in response.text
    assert "min-width: 0;" in response.text
    assert "text-overflow: ellipsis;" in response.text


def test_index_includes_dark_mode_styles_for_main_and_detail_surfaces(tmp_path: Path) -> None:
    data_root, problem_path, outputs_root, result_dir = _prepare_analyze_fixture_files(tmp_path)
    client = TestClient(app)

    response = client.get(
        "/",
        params={
            "data_root": str(data_root),
            "problem_file": str(problem_path),
            "result_roots": str(outputs_root),
            "result_dir": str(result_dir),
            "view_mode": "analyze",
            "problem_id": "0002",
        },
    )

    assert response.status_code == 200
    assert "<meta name=\"color-scheme\" content=\"light dark\">" in response.text
    assert "color-scheme: light dark;" in response.text
    assert "@media (prefers-color-scheme: dark)" in response.text
    assert "--page-bg: #0f172a;" in response.text
    assert ".detail-header {" in response.text
    assert ".prompt-section," in response.text
    assert ".prediction-card {" in response.text
    assert ".trace-detail-section," in response.text


def test_index_corpus_table_cells_have_mobile_card_labels(tmp_path: Path) -> None:
    data_root, problem_path, outputs_root, result_dir = _prepare_sft_corpus_fixture_files(tmp_path, num_rows=1)
    client = TestClient(app)

    response = client.get(
        "/",
        params={
            "data_root": str(data_root),
            "problem_file": str(problem_path),
            "result_roots": str(outputs_root),
            "result_dir": str(result_dir),
            "view_mode": "corpus",
        },
    )

    assert response.status_code == 200
    assert 'data-label="Source ID"' in response.text
    assert 'data-label="Type"' in response.text
    assert 'data-label="Output Tokens"' in response.text
    assert 'data-label="GT"' in response.text


def test_index_analyze_view_shows_output_token_count_column(tmp_path: Path, monkeypatch) -> None:
    def fake_count_text_tokens(text: str) -> int:
        if "Wonderland" in text:
            raise AssertionError("問題文ではなく出力側を数える")
        return 99

    monkeypatch.setattr("app.evaluation_viewer.count_text_tokens", fake_count_text_tokens, raising=False)
    data_root, problem_path, outputs_root, result_dir = _prepare_analyze_fixture_files(tmp_path)
    client = TestClient(app)

    response = client.get(
        "/",
        params={
            "data_root": str(data_root),
            "problem_file": str(problem_path),
            "result_roots": str(outputs_root),
            "result_dir": str(result_dir),
            "view_mode": "analyze",
            "problem_id": "0002",
        },
    )

    assert response.status_code == 200
    assert ">Output Tokens<" in response.text
    assert '<td class="token-count-number" data-label="Output Tokens">2</td>' in response.text


def test_index_analyze_view_caches_missing_output_token_counts(tmp_path: Path, monkeypatch) -> None:
    counted_texts: list[str] = []

    def fake_count_text_tokens(text: str) -> int:
        if "Wonderland" in text:
            raise AssertionError("問題文ではなく raw output を数える")
        counted_texts.append(text)
        return 77 if text == r"\boxed{17.50}" else 66

    monkeypatch.setattr("app.evaluation_viewer.count_text_tokens", fake_count_text_tokens, raising=False)
    data_root, problem_path, outputs_root = _prepare_fixture_files(tmp_path)
    result_dir = outputs_root / "eval" / "002_solver_b"
    client = TestClient(app)

    response = client.get(
        "/",
        params={
            "data_root": str(data_root),
            "problem_file": str(problem_path),
            "result_roots": str(outputs_root),
            "result_dir": str(result_dir),
            "view_mode": "analyze",
            "problem_id": "0002",
        },
    )

    assert response.status_code == 200
    assert r"\boxed{17.50}" in counted_texts
    assert '<td class="token-count-number" data-label="Output Tokens">77</td>' in response.text
    cache_path = result_dir / "viewer_token_counts.json"
    assert cache_path.exists()
    assert json.loads(cache_path.read_text(encoding="utf-8"))["entries"]

    def fail_on_cache_miss(text: str) -> int:
        raise AssertionError(f"cache miss: {text}")

    monkeypatch.setattr("app.evaluation_viewer.count_text_tokens", fail_on_cache_miss, raising=False)
    second_response = client.get(
        "/",
        params={
            "data_root": str(data_root),
            "problem_file": str(problem_path),
            "result_roots": str(outputs_root),
            "result_dir": str(result_dir),
            "view_mode": "analyze",
            "problem_id": "0002",
        },
    )

    assert second_response.status_code == 200
    assert '<td class="token-count-number" data-label="Output Tokens">77</td>' in second_response.text


def test_index_analyze_mode_filters_correct_rows_using_problem_status(tmp_path: Path) -> None:
    data_root, problem_path, outputs_root, result_dir = _prepare_analyze_fixture_files(tmp_path)
    client = TestClient(app)

    response = client.get(
        "/",
        params={
            "data_root": str(data_root),
            "problem_file": str(problem_path),
            "result_roots": str(outputs_root),
            "result_dir": str(result_dir),
            "view_mode": "analyze",
            "analyze_focus": "correct",
        },
    )

    assert response.status_code == 200
    assert 'class="analyze-table"' in response.text
    assert response.text.count('data-problem-id="') == 2
    assert 'data-problem-id="0001"' in response.text
    assert 'data-problem-id="0003"' in response.text
    assert 'data-problem-id="0002"' not in response.text
    assert 'status-correct' in response.text


def test_index_analyze_mode_keeps_selected_problem_detail_visible(tmp_path: Path) -> None:
    data_root, problem_path, outputs_root, result_dir = _prepare_analyze_fixture_files(tmp_path)
    client = TestClient(app)

    response = client.get(
        "/",
        params={
            "data_root": str(data_root),
            "problem_file": str(problem_path),
            "result_roots": str(outputs_root),
            "result_dir": str(result_dir),
            "view_mode": "analyze",
            "problem_id": "0002",
        },
    )

    assert response.status_code == 200
    assert 'class="detail-overlay visible"' in response.text
    assert ">Raw Output<" in response.text
    assert r"\boxed" in response.text
    assert "{17.49}" in response.text
    assert '["view_mode", "analyze"]' in response.text


def test_index_analyze_mode_paginates_rows_and_shows_google_like_navigation(tmp_path: Path) -> None:
    data_root, problem_path, outputs_root, result_dir = _prepare_analyze_limit_fixture_files(tmp_path)
    client = TestClient(app)

    first_page_response = client.get(
        "/",
        params={
            "data_root": str(data_root),
            "problem_file": str(problem_path),
            "result_roots": str(outputs_root),
            "result_dir": str(result_dir),
            "view_mode": "analyze",
            "analyze_focus": "worst",
            "page": "1",
        },
    )
    second_page_response = client.get(
        "/",
        params={
            "data_root": str(data_root),
            "problem_file": str(problem_path),
            "result_roots": str(outputs_root),
            "result_dir": str(result_dir),
            "view_mode": "analyze",
            "analyze_focus": "worst",
            "page": "2",
        },
    )

    assert first_page_response.status_code == 200
    assert first_page_response.text.count('data-problem-id="') == 20
    assert 'data-problem-id="0000"' in first_page_response.text
    assert 'data-problem-id="0019"' in first_page_response.text
    assert 'data-problem-id="0020"' not in first_page_response.text
    assert "1-20 / 25" in first_page_response.text
    assert ">Prev<" in first_page_response.text
    assert ">Next<" in first_page_response.text

    assert second_page_response.status_code == 200
    assert second_page_response.text.count('data-problem-id="') == 5
    assert 'data-problem-id="0020"' in second_page_response.text
    assert 'data-problem-id="0024"' in second_page_response.text
    assert 'data-problem-id="0019"' not in second_page_response.text
    assert "21-25 / 25" in second_page_response.text
    assert "page=1" in second_page_response.text
    assert "page=2" in second_page_response.text


def test_index_enables_corpus_tab_for_sft_run_and_paginates_training_rows(tmp_path: Path) -> None:
    data_root, problem_path, outputs_root, experiment_root = _prepare_sft_corpus_fixture_files(tmp_path, num_rows=25)
    client = TestClient(app)

    response = client.get(
        "/",
        params={
            "data_root": str(data_root),
            "problem_file": str(problem_path),
            "result_roots": str(outputs_root),
            "result_dir": str(experiment_root),
            "view_mode": "corpus",
            "page": "2",
            "corpus_id": "text_cipher:20",
        },
    )

    assert response.status_code == 200
    assert 'class="view-mode-link active"' in response.text
    assert 'class="corpus-table"' in response.text
    assert ">Dataset<" not in response.text
    assert ">Type<" in response.text
    assert ">Source ID<" in response.text
    assert ">GT<" in response.text
    assert ">Template<" not in response.text
    assert "21-25 / 25" in response.text
    assert 'data-corpus-id="text_cipher:20"' in response.text
    assert 'data-corpus-id="text_cipher:24"' in response.text
    assert 'data-corpus-id="text_cipher:19"' not in response.text
    assert 'class="prompt-preview"' in response.text
    assert "In Alice&#39;s Wonderland, secret encryption rules are used on text." in response.text


def test_index_enables_corpus_tab_for_sft_run_with_only_run_metadata(tmp_path: Path) -> None:
    data_root, problem_path, outputs_root, experiment_root = _prepare_sft_running_fixture_files(tmp_path, num_rows=3)
    request = _build_test_request("/")
    context = evaluation_viewer._build_view_context(
        request=request,
        data_root=str(data_root),
        problem_file=str(problem_path),
        result_roots=str(outputs_root),
        result_dir=str(experiment_root),
        compare_result_dirs=[],
        focus_result_dir=None,
        query="",
        status_filter="all",
        view_mode="corpus",
        analyze_focus="worst",
        page="1",
        problem_id=None,
        corpus_id="text_cipher:1",
    )
    html = evaluation_viewer.templates.get_template("evaluation_viewer.html").render(**context)

    assert str(experiment_root) in html
    assert 'class="view-mode-link active"' in html
    assert 'class="corpus-table"' in html
    assert "running reasoning 1" in html
    assert "No runs found" not in html
    assert 'class="run-config-expander"' in html
    assert "Resolved Config YAML" in html
    assert 'id="run-config-copy"' in html
    assert "experiment_name: 022_running_only" in html


def test_index_enables_corpus_tab_for_sft_run_with_only_resolved_config(tmp_path: Path) -> None:
    data_root, problem_path, outputs_root, experiment_root = _prepare_sft_config_only_fixture_files(
        tmp_path,
        num_rows=3,
    )
    client = TestClient(app)

    response = client.get(
        "/",
        params={
            "data_root": str(data_root),
            "problem_file": str(problem_path),
            "result_roots": str(outputs_root),
            "result_dir": str(experiment_root),
            "view_mode": "corpus",
            "corpus_id": "text_cipher:1",
        },
    )

    assert response.status_code == 200
    assert str(experiment_root) in response.text
    assert 'class="view-mode-link active"' in response.text
    assert 'class="corpus-table"' in response.text
    assert "config-only reasoning 1" in response.text
    assert "No runs found" not in response.text
    assert "experiment_name: 041_config_only" in response.text


def test_index_corpus_view_shows_output_token_count_column(tmp_path: Path, monkeypatch) -> None:
    def fake_count_text_tokens(text: str) -> int:
        if "Example pattern" in text:
            raise AssertionError("問題文ではなく assistant 出力を数える")
        if "cipher reasoning 20" in text and r"\boxed{decoded answer 20}" in text:
            return 42
        return 40

    monkeypatch.setattr("app.evaluation_viewer.count_text_tokens", fake_count_text_tokens, raising=False)
    data_root, problem_path, outputs_root, experiment_root = _prepare_sft_corpus_fixture_files(tmp_path, num_rows=25)
    client = TestClient(app)

    response = client.get(
        "/",
        params={
            "data_root": str(data_root),
            "problem_file": str(problem_path),
            "result_roots": str(outputs_root),
            "result_dir": str(experiment_root),
            "view_mode": "corpus",
            "page": "2",
            "corpus_id": "text_cipher:20",
        },
    )

    assert response.status_code == 200
    assert ">Output Tokens<" in response.text
    assert '<td class="token-count-number" data-label="Output Tokens">42</td>' in response.text


def test_index_corpus_view_shows_corpus_output_token_sum(tmp_path: Path, monkeypatch) -> None:
    counted_texts: list[str] = []

    def fake_count_text_tokens(text: str) -> int:
        if "Example pattern" in text:
            raise AssertionError("問題文ではなく assistant 出力を数える")
        counted_texts.append(text)
        return 1300

    monkeypatch.setattr("app.evaluation_viewer.count_text_tokens", fake_count_text_tokens, raising=False)
    data_root, problem_path, outputs_root, experiment_root = _prepare_sft_corpus_fixture_files(tmp_path, num_rows=25)
    client = TestClient(app)

    response = client.get(
        "/",
        params={
            "data_root": str(data_root),
            "problem_file": str(problem_path),
            "result_roots": str(outputs_root),
            "result_dir": str(experiment_root),
            "view_mode": "corpus",
            "page": "2",
        },
    )

    assert response.status_code == 200
    token_sum_pill = '<div class="accuracy-pill corpus-token-sum">Corpus Output Tokens 32,500</div>'
    assert token_sum_pill in response.text
    assert (
        response.text.index("Total 25 / Filtered 25 / Shown 5")
        < response.text.index('<div class="stats-accuracy">')
        < response.text.index(token_sum_pill)
        < response.text.index('<div class="pagination-bar">')
    )
    assert "Visible Accuracy" not in response.text
    assert len(counted_texts) == 25


def test_corpus_detail_renders_selected_training_record(tmp_path: Path) -> None:
    data_root, problem_path, outputs_root, experiment_root = _prepare_sft_corpus_fixture_files(tmp_path, num_rows=3)
    client = TestClient(app)

    response = client.get(
        "/corpus-detail",
        params={
            "data_root": str(data_root),
            "problem_file": str(problem_path),
            "result_roots": str(outputs_root),
            "result_dir": str(experiment_root),
            "corpus_id": "text_cipher:1",
        },
    )

    assert response.status_code == 200
    assert "text_cipher:1" in response.text
    assert "cipher reasoning 1" in response.text
    assert "\\boxed{decoded answer 1}" in response.text


def test_corpus_detail_hides_resolved_config_yaml_for_sft_run(tmp_path: Path) -> None:
    data_root, problem_path, outputs_root, experiment_root = _prepare_sft_corpus_fixture_files(tmp_path, num_rows=3)
    request = _build_test_request("/corpus-detail")
    context = evaluation_viewer._build_corpus_detail_context(
        request=request,
        data_root=str(data_root),
        problem_file=str(problem_path),
        result_roots=str(outputs_root),
        result_dir=str(experiment_root),
        query="",
        view_mode="corpus",
        page="1",
        corpus_id="text_cipher:1",
    )
    html = evaluation_viewer.templates.get_template("corpus_detail.html").render(**context)

    assert "Resolved Config YAML" not in html
    assert "experiment_name: 020_corpus_demo" not in html
    assert 'data-copy-target="corpus-resolved-config-copy"' not in html


def test_index_corpus_view_shows_equation_transformation_subtype_label(tmp_path: Path) -> None:
    data_root, problem_path, outputs_root, experiment_root = _prepare_equation_transformation_corpus_fixture_files(tmp_path)
    client = TestClient(app)

    response = client.get(
        "/",
        params={
            "data_root": str(data_root),
            "problem_file": str(problem_path),
            "result_roots": str(outputs_root),
            "result_dir": str(experiment_root),
            "view_mode": "corpus",
        },
    )

    assert response.status_code == 200
    assert "Equation Transformation / Numeric Guess" in response.text
    assert "Equation Transformation / Numeric Deduce" in response.text
    assert "Equation Transformation / Pure Symbol Guess" in response.text
    assert "Equation Transformation / Pure Symbol Deduce" in response.text


def test_corpus_detail_shows_equation_transformation_subtype_badge(tmp_path: Path) -> None:
    data_root, problem_path, outputs_root, experiment_root = _prepare_equation_transformation_corpus_fixture_files(tmp_path)
    client = TestClient(app)

    response = client.get(
        "/corpus-detail",
        params={
            "data_root": str(data_root),
            "problem_file": str(problem_path),
            "result_roots": str(outputs_root),
            "result_dir": str(experiment_root),
            "corpus_id": "equation_transformation:3",
        },
    )

    assert response.status_code == 200
    assert "Equation Transformation" in response.text
    assert "Pure Symbol Deduce" in response.text


def test_index_hides_baseline_compare_controls_and_summary_table(tmp_path: Path) -> None:
    data_root, problem_path, outputs_root = _prepare_fixture_files(tmp_path)
    client = TestClient(app)
    baseline_result_dir = outputs_root / "eval" / "001_solver_a"
    target_result_dir = outputs_root / "eval" / "002_solver_b"
    secondary_target_dir = outputs_root / "eval" / "003_solver_c"

    response = client.get(
        "/",
        params=[
            ("data_root", str(data_root)),
            ("problem_file", str(problem_path)),
            ("result_roots", str(outputs_root)),
            ("result_dir", str(baseline_result_dir)),
            ("compare_result_dirs", str(target_result_dir)),
            ("compare_result_dirs", str(secondary_target_dir)),
            ("focus_result_dir", str(target_result_dir)),
        ],
    )

    assert response.status_code == 200
    assert 'id="compare_result_dirs"' not in response.text
    assert 'name="compare_result_dirs"' not in response.text
    assert 'id="focus_result_dir"' not in response.text
    assert "Baseline Compare" not in response.text


def test_index_compare_mode_forces_grid_even_when_analyze_is_requested(tmp_path: Path) -> None:
    data_root, problem_path, outputs_root = _prepare_fixture_files(tmp_path)
    client = TestClient(app)
    baseline_result_dir = outputs_root / "eval" / "001_solver_a"
    target_result_dir = outputs_root / "eval" / "002_solver_b"

    response = client.get(
        "/",
        params=[
            ("data_root", str(data_root)),
            ("problem_file", str(problem_path)),
            ("result_roots", str(outputs_root)),
            ("result_dir", str(baseline_result_dir)),
            ("compare_result_dirs", str(target_result_dir)),
            ("focus_result_dir", str(target_result_dir)),
            ("view_mode", "analyze"),
        ],
    )

    assert response.status_code == 200
    assert 'class="problem-grid"' in response.text
    assert 'class="analyze-table"' not in response.text


def test_index_uses_baseline_compare_status_classes_in_problem_grid(tmp_path: Path) -> None:
    data_root, problem_path, outputs_root = _prepare_fixture_files(tmp_path)
    client = TestClient(app)
    baseline_result_dir = outputs_root / "eval" / "001_solver_a"
    target_result_dir = outputs_root / "eval" / "002_solver_b"

    response = client.get(
        "/",
        params=[
            ("data_root", str(data_root)),
            ("problem_file", str(problem_path)),
            ("result_roots", str(outputs_root)),
            ("result_dir", str(baseline_result_dir)),
            ("compare_result_dirs", str(target_result_dir)),
            ("focus_result_dir", str(target_result_dir)),
        ],
    )

    assert response.status_code == 200
    assert 'class="problem-box status-baseline_only_correct selected"' in response.text
    assert 'class="problem-box status-target_only_correct"' in response.text


def test_index_compare_mode_keeps_baseline_problem_scope_and_missing_targets_in_grid(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    data_root.mkdir()
    problem_path = data_root / "train.csv"
    outputs_root = tmp_path / "outputs"
    outputs_root.mkdir()
    eval_root = outputs_root / "eval"
    eval_root.mkdir()

    problem_path.write_text(
        (
            "id,prompt,answer\n"
            "0001,In Alice's Wonderland numbers are secretly converted into a different numeral system.,42\n"
            "0002,In Alice's Wonderland a secret unit conversion is applied to measurements.,17.50\n"
            "0003,In Alices Wonderland secret encryption rules are used on text.,cat imagines book\n"
        ),
        encoding="utf-8",
    )

    baseline_root = eval_root / "001_solver_a"
    baseline_root.mkdir()
    (baseline_root / "results.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"id": "0001", "solver": "solver_a", "prediction": "42", "raw_output": "42"}),
                json.dumps({"id": "0002", "solver": "solver_a", "prediction": "17.49", "raw_output": "17.49"}),
                json.dumps(
                    {
                        "id": "0003",
                        "solver": "solver_a",
                        "prediction": "cat imagines book",
                        "raw_output": "cat imagines book",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    target_root = eval_root / "002_solver_b"
    target_root.mkdir()
    (target_root / "results.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"id": "0001", "solver": "solver_b", "prediction": "41", "raw_output": "\\boxed{41}"}),
                json.dumps({"id": "0002", "solver": "solver_b", "prediction": "17.50", "raw_output": "\\boxed{17.50}"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    client = TestClient(app)
    response = client.get(
        "/",
        params=[
            ("data_root", str(data_root)),
            ("problem_file", str(problem_path)),
            ("result_roots", str(outputs_root)),
            ("result_dir", str(baseline_root)),
            ("compare_result_dirs", str(target_root)),
            ("focus_result_dir", str(target_root)),
        ],
    )

    assert response.status_code == 200
    assert "Total 3 / Filtered 3 / Shown 3" in response.text
    assert response.text.count('class="problem-box') == 3


def test_index_compare_mode_does_not_use_two_pane_top_strip(tmp_path: Path) -> None:
    data_root, problem_path, outputs_root = _prepare_fixture_files(tmp_path)
    client = TestClient(app)

    response = client.get(
        "/",
        params=[
            ("data_root", str(data_root)),
            ("problem_file", str(problem_path)),
            ("result_roots", str(outputs_root)),
            ("result_dir", str(outputs_root / "eval" / "001_solver_a")),
            ("compare_result_dirs", str(outputs_root / "eval" / "002_solver_b")),
            ("focus_result_dir", str(outputs_root / "eval" / "002_solver_b")),
        ],
    )

    assert response.status_code == 200
    assert 'class="top-strip has-secondary"' not in response.text
    assert "grid-template-columns: minmax(0, 1.5fr) minmax(300px, 420px);" not in response.text


def test_index_hides_problem_file_selector(tmp_path: Path) -> None:
    data_root, _, outputs_root = _prepare_fixture_files(tmp_path)
    client = TestClient(app)

    response = client.get(
        "/",
        params={
            "data_root": str(data_root),
            "result_roots": str(outputs_root),
        },
    )

    assert response.status_code == 200
    assert 'id="problem_file"' not in response.text
    assert 'name="problem_file"' not in response.text
    assert ">Problem File<" not in response.text


def test_index_uses_experiment_directory_for_nested_eval_results(tmp_path: Path) -> None:
    data_root, problem_path, outputs_root, experiment_root = _prepare_nested_eval_fixture_files(tmp_path)
    client = TestClient(app)

    response = client.get(
        "/",
        params={
            "data_root": str(data_root),
            "problem_file": str(problem_path),
            "result_roots": str(outputs_root),
        },
    )

    assert response.status_code == 200
    assert str(experiment_root) in response.text
    assert str(experiment_root / "eval" / "bit_manipulation") not in response.text
    assert str(experiment_root / "eval" / "numeral_system") not in response.text


def test_index_uses_metadata_problem_scope_for_single_family_eval(tmp_path: Path) -> None:
    data_root, problem_path, outputs_root, experiment_root = _prepare_single_family_eval_scope_fixture_files(tmp_path)
    client = TestClient(app)

    response = client.get(
        "/",
        params={
            "data_root": str(data_root),
            "problem_file": str(problem_path),
            "result_roots": str(outputs_root),
            "result_dir": str(experiment_root),
        },
    )

    assert response.status_code == 200
    assert "Total 2 / Filtered 2 / Shown 2" in response.text
    assert "Cipher (2)" in response.text
    assert "Numeral (" not in response.text
    assert "Gravity (" not in response.text
    assert response.text.count('class="problem-box') == 2


def test_index_compare_mode_uses_baseline_metadata_problem_scope(tmp_path: Path) -> None:
    data_root, problem_path, outputs_root, experiment_root = _prepare_single_family_eval_scope_fixture_files(tmp_path)
    compare_root = outputs_root / "eval" / "009_compare_solver"
    compare_root.mkdir(parents=True)
    compare_problem_path = data_root / "compare_scope.csv"
    compare_problem_path.write_text(
        (
            "id,prompt,answer\n"
            "0001,In Alice's Wonderland numbers are secretly converted into a different numeral system.,LI\n"
            "0002,In Alices Wonderland secret encryption rules are used on text.,cat imagines book\n"
        ),
        encoding="utf-8",
    )
    (compare_root / "results.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "id": "0001",
                        "solver": "009_compare_solver",
                        "prediction": "LI",
                        "raw_output": "\\boxed{LI}",
                    }
                ),
                json.dumps(
                    {
                        "id": "0002",
                        "solver": "009_compare_solver",
                        "prediction": "cat imagines book",
                        "raw_output": "\\boxed{cat imagines book}",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (compare_root / "metadata.json").write_text(
        json.dumps({"problem_file": str(compare_problem_path), "num_problems": 2}) + "\n",
        encoding="utf-8",
    )

    client = TestClient(app)
    response = client.get(
        "/",
        params=[
            ("data_root", str(data_root)),
            ("problem_file", str(problem_path)),
            ("result_roots", str(outputs_root)),
            ("result_dir", str(experiment_root)),
            ("compare_result_dirs", str(compare_root)),
            ("focus_result_dir", str(compare_root)),
        ],
    )

    assert response.status_code == 200
    assert "Total 2 / Filtered 2 / Shown 2" in response.text
    assert "Cipher (2)" in response.text
    assert "Numeral (" not in response.text
    assert response.text.count('class="problem-box') == 2


def test_index_skips_problem_file_discovery_when_result_metadata_is_available(tmp_path: Path, monkeypatch) -> None:
    _, _, outputs_root, experiment_root = _prepare_single_family_eval_scope_fixture_files(tmp_path)
    client = TestClient(app)

    def fail_discovery(*args: object, **kwargs: object) -> list[Path]:
        raise AssertionError("result metadata が使える場合は problem file 探索は不要")

    monkeypatch.setattr("app.evaluation_viewer.discover_problem_files", fail_discovery)

    response = client.get(
        "/",
        params={
            "data_root": str(tmp_path / "missing-data-root"),
            "result_roots": str(outputs_root),
            "result_dir": str(experiment_root),
        },
    )

    assert response.status_code == 200
    assert "Total 2 / Filtered 2 / Shown 2" in response.text
    assert "Cipher (2)" in response.text


def test_index_uses_union_of_metadata_problem_files_for_experiment_directory(tmp_path: Path) -> None:
    data_root, problem_path, outputs_root, experiment_root = _prepare_nested_eval_fixture_files(tmp_path, include_extra_train_rows=True)
    client = TestClient(app)

    response = client.get(
        "/",
        params={
            "data_root": str(data_root),
            "problem_file": str(problem_path),
            "result_roots": str(outputs_root),
            "result_dir": str(experiment_root),
        },
    )

    assert response.status_code == 200
    assert "Total 2 / Filtered 2 / Shown 2" in response.text
    assert "Bit Manipulation (1)" in response.text
    assert "Numeral (1)" in response.text
    assert "Cipher (" not in response.text
    assert "Gravity (" not in response.text
    assert response.text.count('class="problem-box') == 2


def test_index_sets_page_icon(tmp_path: Path) -> None:
    data_root, problem_path, outputs_root = _prepare_fixture_files(tmp_path)
    client = TestClient(app)

    response = client.get(
        "/",
        params={
            "data_root": str(data_root),
            "problem_file": str(problem_path),
            "result_roots": str(outputs_root),
        },
    )

    assert response.status_code == 200
    assert 'rel="icon"' in response.text
    assert "data:image/svg+xml" in response.text


def test_index_hides_extra_explanatory_copy(tmp_path: Path) -> None:
    data_root, problem_path, outputs_root = _prepare_fixture_files(tmp_path)
    client = TestClient(app)

    response = client.get(
        "/",
        params={
            "data_root": str(data_root),
            "problem_file": str(problem_path),
            "result_roots": str(outputs_root),
        },
    )

    assert response.status_code == 200
    assert "`outputs/{task}/{experiment}/` のような run ディレクトリを選ぶだけで表示を切り替えます。" not in response.text
    assert "問題集合は自動判定します。現在:" not in response.text
    assert "補助ファイルは候補に出しません。" not in response.text
    assert "選択中の評価結果に対して各問題が解けたかを色で表示します。" not in response.text


def test_index_shows_filtered_and_group_accuracy_in_problems_section(tmp_path: Path) -> None:
    data_root, problem_path, outputs_root = _prepare_fixture_files(tmp_path)
    client = TestClient(app)

    response = client.get(
        "/",
        params={
            "data_root": str(data_root),
            "problem_file": str(problem_path),
            "result_roots": str(outputs_root),
        },
    )

    assert response.status_code == 200
    assert "Visible Accuracy 50.0%" in response.text
    assert "Overall Accuracy" not in response.text
    assert "Accuracy 100.0%" in response.text
    assert "Accuracy 0.0%" in response.text


def test_index_analyze_view_shows_equation_transformation_subtype_label(tmp_path: Path) -> None:
    data_root, problem_path, outputs_root, result_dir = _prepare_equation_transformation_subtype_fixture_files(tmp_path)
    client = TestClient(app)

    response = client.get(
        "/",
        params={
            "data_root": str(data_root),
            "problem_file": str(problem_path),
            "result_roots": str(outputs_root),
            "result_dir": str(result_dir),
            "view_mode": "analyze",
        },
    )

    assert response.status_code == 200
    assert "Equation Transformation / Numeric Guess" in response.text
    assert "Equation Transformation / Numeric Deduce" in response.text
    assert "Equation Transformation / Pure Symbol Guess" in response.text
    assert "Equation Transformation / Pure Symbol Deduce" in response.text


def test_problem_detail_renders_predictions_for_selected_problem(tmp_path: Path) -> None:
    data_root, problem_path, outputs_root = _prepare_fixture_files(tmp_path)
    client = TestClient(app)
    selected_result_dir = outputs_root / "eval" / "002_solver_b"

    response = client.get(
        "/problem-detail",
        params={
            "data_root": str(data_root),
            "problem_file": str(problem_path),
            "result_roots": str(outputs_root),
            "result_dir": str(selected_result_dir),
            "problem_id": "0002",
        },
    )

    assert response.status_code == 200
    assert "0002" in response.text
    assert "solver_b" in response.text
    assert "\\boxed{17.50}" in response.text


def test_problem_detail_shows_equation_transformation_subtype_badge(tmp_path: Path) -> None:
    data_root, problem_path, outputs_root, result_dir = _prepare_equation_transformation_subtype_fixture_files(tmp_path)
    client = TestClient(app)

    response = client.get(
        "/problem-detail",
        params={
            "data_root": str(data_root),
            "problem_file": str(problem_path),
            "result_roots": str(outputs_root),
            "result_dir": str(result_dir),
            "problem_id": "0004",
        },
    )

    assert response.status_code == 200
    assert "Equation Transformation" in response.text
    assert "Pure Symbol Deduce" in response.text


def test_problem_detail_uses_explicit_result_dir_without_discovering_directory_list(
    tmp_path: Path,
    monkeypatch,
) -> None:
    data_root, problem_path, outputs_root = _prepare_fixture_files(tmp_path)
    client = TestClient(app)
    selected_result_dir = outputs_root / "eval" / "002_solver_b"

    def fail_discovery(*args: object, **kwargs: object) -> list[Path]:
        raise AssertionError("problem-detail では結果ディレクトリ再探索は不要")

    monkeypatch.setattr("app.evaluation_viewer.discover_result_directories", fail_discovery)

    response = client.get(
        "/problem-detail",
        params={
            "data_root": str(data_root),
            "problem_file": str(problem_path),
            "result_roots": str(outputs_root),
            "result_dir": str(selected_result_dir),
            "problem_id": "0002",
        },
    )

    assert response.status_code == 200
    assert "0002" in response.text
    assert "solver_b" in response.text


def test_problem_detail_shows_raw_output_inline(tmp_path: Path) -> None:
    data_root, problem_path, outputs_root = _prepare_fixture_files(tmp_path)
    client = TestClient(app)
    selected_result_dir = outputs_root / "eval" / "002_solver_b"

    response = client.get(
        "/problem-detail",
        params={
            "data_root": str(data_root),
            "problem_file": str(problem_path),
            "result_roots": str(outputs_root),
            "result_dir": str(selected_result_dir),
            "problem_id": "0002",
        },
    )

    assert response.status_code == 200
    assert 'class="raw-output"' in response.text
    assert 'class="raw-output-details"' not in response.text
    assert ">Raw Output<" in response.text


def test_problem_detail_renders_logprob_trace_inside_raw_output_without_extra_spacing(tmp_path: Path) -> None:
    data_root, problem_path, outputs_root = _prepare_fixture_files(tmp_path)
    client = TestClient(app)
    selected_result_dir = outputs_root / "eval" / "002_solver_b"
    (selected_result_dir / "raw").mkdir()
    (selected_result_dir / "raw" / "0002.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "token_index": 0,
                        "segment": "prompt",
                        "token_id": 11,
                        "text": "__TRACE_PROMPT__",
                        "logprob": None,
                    }
                ),
                json.dumps(
                    {
                        "token_index": 0,
                        "segment": "completion",
                        "token_id": 101,
                        "text": r"\boxed",
                        "logprob": -0.25,
                    }
                ),
                json.dumps(
                    {
                        "token_index": 1,
                        "segment": "completion",
                        "token_id": 102,
                        "text": "{17.50}",
                        "logprob": -3.5,
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (selected_result_dir / "results.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"id": "0001", "solver": "solver_b", "prediction": "41", "raw_output": "\\boxed{41}"}),
                json.dumps(
                    {
                        "id": "0002",
                        "solver": "solver_b",
                        "prediction": "17.50",
                        "raw_output": "\\boxed{17.50}",
                        "completion_token_count": 2,
                        "completion_avg_logprob": -1.875,
                        "completion_min_logprob": -3.5,
                        "raw_trace_path": "raw/0002.jsonl",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    response = client.get(
        "/problem-detail",
        params={
            "data_root": str(data_root),
            "problem_file": str(problem_path),
            "result_roots": str(outputs_root),
            "result_dir": str(selected_result_dir),
            "problem_id": "0002",
        },
    )

    assert response.status_code == 200
    assert ">Logprob Trace<" in response.text
    assert ">Worst Tokens<" in response.text
    assert response.text.index(">Logprob Trace<") < response.text.index(">Raw Output<")
    assert "Avg Logprob" in response.text
    assert "Min Logprob" in response.text
    assert 'class="logprob-token-stream"' not in response.text
    assert 'class="raw-output raw-output-logprob"' not in response.text
    assert 'class="raw-output">' in response.text
    assert "max-height: min(40vh, 320px);" not in response.text
    assert "overflow: auto;" not in response.text
    assert "__TRACE_PROMPT__" not in response.text
    assert r'\boxed</span><span class="logprob-token completion"' in response.text
    assert "--logprob-strength: 0.000" in response.text
    assert "--logprob-bg: transparent;" in response.text
    assert "--logprob-text: #111827;" in response.text
    assert "--logprob-strength: 1.000" in response.text
    assert "background: var(--logprob-bg);" in response.text
    assert "color: var(--logprob-text);" in response.text
    assert "--logprob-bg-dark: rgba(245, 158, 11," in response.text
    assert "background: hsl(47 100%" not in response.text
    assert "{17.50}" in response.text


def test_problem_detail_prioritizes_prediction_and_hides_source(tmp_path: Path) -> None:
    data_root, problem_path, outputs_root = _prepare_fixture_files(tmp_path)
    client = TestClient(app)
    selected_result_dir = outputs_root / "eval" / "002_solver_b"

    response = client.get(
        "/problem-detail",
        params={
            "data_root": str(data_root),
            "problem_file": str(problem_path),
            "result_roots": str(outputs_root),
            "result_dir": str(selected_result_dir),
            "problem_id": "0002",
        },
    )

    assert response.status_code == 200
    assert 'class="prediction-value"' in response.text
    assert 'class="prediction-table"' not in response.text
    assert ">Source<" not in response.text
    assert 'class="prediction-source"' not in response.text


def test_index_problem_detail_adds_copy_buttons_to_prompt_prediction_and_raw_output(tmp_path: Path) -> None:
    data_root, problem_path, outputs_root = _prepare_fixture_files(tmp_path)
    client = TestClient(app)
    selected_result_dir = outputs_root / "eval" / "002_solver_b"

    response = client.get(
        "/",
        params={
            "data_root": str(data_root),
            "problem_file": str(problem_path),
            "result_roots": str(outputs_root),
            "result_dir": str(selected_result_dir),
            "problem_id": "0002",
        },
    )

    assert response.status_code == 200
    assert 'class="copy-button"' in response.text
    assert 'data-copy-target="problem-prompt-copy"' in response.text
    assert 'data-copy-target="prediction-0-copy"' in response.text
    assert 'data-copy-target="raw-output-0-copy"' in response.text
    assert 'data-copy-label="Problem Prompt"' in response.text
    assert 'data-copy-label="Prediction"' in response.text
    assert 'data-copy-label="Raw Output"' in response.text
    assert "navigator.clipboard.writeText" in response.text


def test_corpus_detail_adds_copy_buttons_to_training_text_blocks(tmp_path: Path) -> None:
    data_root, problem_path, outputs_root, experiment_root = _prepare_sft_corpus_fixture_files(tmp_path, num_rows=3)
    client = TestClient(app)

    response = client.get(
        "/corpus-detail",
        params={
            "data_root": str(data_root),
            "problem_file": str(problem_path),
            "result_roots": str(outputs_root),
            "result_dir": str(experiment_root),
            "corpus_id": "text_cipher:1",
        },
    )

    assert response.status_code == 200
    assert 'class="copy-button"' in response.text
    assert 'data-copy-target="corpus-user-prompt-copy"' in response.text
    assert 'data-copy-target="corpus-assistant-reasoning-copy"' in response.text
    assert 'data-copy-target="corpus-assistant-answer-copy"' in response.text
    assert 'data-copy-label="User Prompt"' in response.text
    assert 'data-copy-label="Assistant Reasoning"' in response.text
    assert 'data-copy-label="Assistant Answer"' in response.text


def test_problem_detail_prioritizes_baseline_then_focus_target_in_compare_mode(tmp_path: Path) -> None:
    data_root, problem_path, outputs_root = _prepare_fixture_files(tmp_path)
    client = TestClient(app)
    baseline_result_dir = outputs_root / "eval" / "001_solver_a"
    focus_result_dir = outputs_root / "eval" / "002_solver_b"
    secondary_target_dir = outputs_root / "eval" / "003_solver_c"

    response = client.get(
        "/problem-detail",
        params=[
            ("data_root", str(data_root)),
            ("problem_file", str(problem_path)),
            ("result_roots", str(outputs_root)),
            ("result_dir", str(baseline_result_dir)),
            ("compare_result_dirs", str(focus_result_dir)),
            ("compare_result_dirs", str(secondary_target_dir)),
            ("focus_result_dir", str(focus_result_dir)),
            ("problem_id", "0002"),
        ],
    )

    assert response.status_code == 200
    assert response.text.index("001_solver_a") < response.text.index("002_solver_b") < response.text.index("003_solver_c")


def test_problem_detail_compare_mode_does_not_collapse_full_experiment_frame(
    tmp_path: Path,
    monkeypatch,
) -> None:
    data_root, problem_path, outputs_root = _prepare_fixture_files(tmp_path)
    client = TestClient(app)
    baseline_result_dir = outputs_root / "eval" / "001_solver_a"
    focus_result_dir = outputs_root / "eval" / "002_solver_b"
    secondary_target_dir = outputs_root / "eval" / "003_solver_c"

    def fail_collapse(*args: object, **kwargs: object) -> object:
        raise AssertionError("problem-detail の比較表示で全量 collapse は不要")

    monkeypatch.setattr("app.evaluation_viewer.collapse_result_frame_to_experiment", fail_collapse)

    response = client.get(
        "/problem-detail",
        params=[
            ("data_root", str(data_root)),
            ("problem_file", str(problem_path)),
            ("result_roots", str(outputs_root)),
            ("result_dir", str(baseline_result_dir)),
            ("compare_result_dirs", str(focus_result_dir)),
            ("compare_result_dirs", str(secondary_target_dir)),
            ("focus_result_dir", str(focus_result_dir)),
            ("problem_id", "0002"),
        ],
    )

    assert response.status_code == 200
    assert "001_solver_a" in response.text
    assert "002_solver_b" in response.text
    assert "003_solver_c" in response.text


def test_problem_detail_compare_mode_shows_missing_focus_target(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    data_root.mkdir()
    problem_path = data_root / "train.csv"
    outputs_root = tmp_path / "outputs"
    outputs_root.mkdir()
    eval_root = outputs_root / "eval"
    eval_root.mkdir()

    problem_path.write_text(
        (
            "id,prompt,answer\n"
            "0001,In Alice's Wonderland numbers are secretly converted into a different numeral system.,42\n"
            "0002,In Alice's Wonderland a secret unit conversion is applied to measurements.,17.50\n"
            "0003,In Alices Wonderland secret encryption rules are used on text.,cat imagines book\n"
        ),
        encoding="utf-8",
    )

    baseline_root = eval_root / "001_solver_a"
    baseline_root.mkdir()
    (baseline_root / "results.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"id": "0001", "solver": "solver_a", "prediction": "42", "raw_output": "42"}),
                json.dumps({"id": "0002", "solver": "solver_a", "prediction": "17.49", "raw_output": "17.49"}),
                json.dumps(
                    {
                        "id": "0003",
                        "solver": "solver_a",
                        "prediction": "cat imagines book",
                        "raw_output": "cat imagines book",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (baseline_root / "metadata.json").write_text(
        json.dumps({"problem_file": str(problem_path), "num_problems": 3}) + "\n",
        encoding="utf-8",
    )

    target_root = eval_root / "002_solver_b"
    target_root.mkdir()
    (target_root / "results.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"id": "0001", "solver": "solver_b", "prediction": "41", "raw_output": "\\boxed{41}"}),
                json.dumps({"id": "0002", "solver": "solver_b", "prediction": "17.50", "raw_output": "\\boxed{17.50}"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (target_root / "metadata.json").write_text(
        json.dumps({"problem_file": str(problem_path), "num_problems": 3}) + "\n",
        encoding="utf-8",
    )

    client = TestClient(app)
    response = client.get(
        "/problem-detail",
        params=[
            ("data_root", str(data_root)),
            ("problem_file", str(problem_path)),
            ("result_roots", str(outputs_root)),
            ("result_dir", str(baseline_root)),
            ("compare_result_dirs", str(target_root)),
            ("focus_result_dir", str(target_root)),
            ("problem_id", "0003"),
        ],
    )

    assert response.status_code == 200
    assert "001_solver_a" in response.text
    assert "002_solver_b" in response.text
    assert '>missing<' in response.text


def test_problem_detail_aggregates_nested_eval_results_from_experiment_directory(tmp_path: Path) -> None:
    data_root, problem_path, outputs_root, experiment_root = _prepare_nested_eval_fixture_files(tmp_path)
    client = TestClient(app)

    response = client.get(
        "/problem-detail",
        params={
            "data_root": str(data_root),
            "problem_file": str(problem_path),
            "result_roots": str(outputs_root),
            "result_dir": str(experiment_root),
            "problem_id": "0002",
        },
    )

    assert response.status_code == 200
    assert "0002" in response.text
    assert "002_unsloth_from_001" in response.text
    assert "\\boxed{LI}" in response.text


def test_index_renders_detail_panel_progressive_enhancement_hooks(tmp_path: Path) -> None:
    data_root, problem_path, outputs_root = _prepare_fixture_files(tmp_path)
    client = TestClient(app)

    response = client.get(
        "/",
        params={
            "data_root": str(data_root),
            "problem_file": str(problem_path),
            "result_roots": str(outputs_root),
        },
    )

    assert response.status_code == 200
    assert 'class="detail-overlay visible"' in response.text
    assert 'id="problem-detail-panel"' in response.text
    assert 'id="problem-link-state"' in response.text
    assert '"detail_path": "problem-detail"' in response.text
    assert '"view_path": ""' in response.text
    assert 'data-detail-url="' not in response.text
    assert "result_file=" not in response.text


def test_index_shows_all_problem_boxes_without_truncation(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    data_root.mkdir()
    problem_path = data_root / "train.csv"
    outputs_root = tmp_path / "outputs"
    outputs_root.mkdir()

    rows = ["id,prompt,answer"]
    for index in range(205):
        rows.append(f"{index:04d},In Alice's Wonderland numbers are secretly converted into a different numeral system.,{index}")
    problem_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    (outputs_root / "solver_a.csv").write_text("id,prediction\n0000,0\n", encoding="utf-8")

    client = TestClient(app)
    response = client.get(
        "/",
        params={
            "data_root": str(data_root),
            "problem_file": str(problem_path),
            "result_roots": str(outputs_root),
        },
    )

    assert response.status_code == 200
    assert response.text.count('class="problem-box') == 205
    assert "Shown 205" in response.text


def test_index_uses_responsive_problem_grid_sizing(tmp_path: Path) -> None:
    data_root, problem_path, outputs_root = _prepare_fixture_files(tmp_path)
    client = TestClient(app)

    response = client.get(
        "/",
        params={
            "data_root": str(data_root),
            "problem_file": str(problem_path),
            "result_roots": str(outputs_root),
        },
    )

    assert response.status_code == 200
    assert "--problem-box-size: clamp(10px, 0.9vw, 14px);" in response.text
    assert "gap: 1px;" in response.text
    assert "padding: 2px;" in response.text
    assert "grid-template-columns: repeat(auto-fit, minmax(var(--problem-box-size), var(--problem-box-size)))" in response.text


def test_index_keeps_selected_problem_box_same_size_as_normal_box(tmp_path: Path) -> None:
    data_root, problem_path, outputs_root = _prepare_fixture_files(tmp_path)
    client = TestClient(app)

    response = client.get(
        "/",
        params={
            "data_root": str(data_root),
            "problem_file": str(problem_path),
            "result_roots": str(outputs_root),
        },
    )

    assert response.status_code == 200
    assert ".problem-box.selected { outline: 2px solid #333; transform: none; z-index: 2; }" in response.text


def test_index_uses_horizontal_top_strip_without_two_pane_shell(tmp_path: Path) -> None:
    data_root, problem_path, outputs_root = _prepare_fixture_files(tmp_path)
    client = TestClient(app)

    response = client.get(
        "/",
        params={
            "data_root": str(data_root),
            "problem_file": str(problem_path),
            "result_roots": str(outputs_root),
        },
    )

    assert response.status_code == 200
    assert 'class="top-strip"' in response.text
    assert 'class="page-shell"' not in response.text
    assert "grid-template-columns: minmax(0, 1.5fr) minmax(300px, 420px);" not in response.text


def test_index_keeps_dataset_groups_in_single_column(tmp_path: Path) -> None:
    data_root, problem_path, outputs_root = _prepare_fixture_files(tmp_path)
    client = TestClient(app)

    response = client.get(
        "/",
        params={
            "data_root": str(data_root),
            "problem_file": str(problem_path),
            "result_roots": str(outputs_root),
        },
    )

    assert response.status_code == 200
    assert "flex-direction: column;" in response.text
    assert "grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));" not in response.text


def test_index_uses_wider_control_grid_on_desktop(tmp_path: Path) -> None:
    data_root, problem_path, outputs_root = _prepare_fixture_files(tmp_path)
    client = TestClient(app)

    response = client.get(
        "/",
        params={
            "data_root": str(data_root),
            "problem_file": str(problem_path),
            "result_roots": str(outputs_root),
        },
    )

    assert response.status_code == 200
    assert "grid-template-columns: repeat(4, minmax(0, 1fr));" in response.text


def test_index_marks_problem_as_solved_when_all_applicable_solvers_are_correct(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    data_root.mkdir()
    problem_path = data_root / "train.csv"
    outputs_root = tmp_path / "outputs"
    outputs_root.mkdir()

    problem_path.write_text(
        "id,prompt,answer\n0001,In Alice's Wonderland numbers are secretly converted into a different numeral system.,42\n",
        encoding="utf-8",
    )
    (outputs_root / "rule_eval.csv").write_text(
        (
            "id,solver,prediction,is_applicable\n"
            "0001,rule_dispatch,42,true\n"
            "0001,rule_numeral_system,42,true\n"
            "0001,rule_bit_manipulation,,false\n"
        ),
        encoding="utf-8",
    )

    client = TestClient(app)
    response = client.get(
        "/",
        params={
            "data_root": str(data_root),
            "problem_file": str(problem_path),
            "result_roots": str(outputs_root),
        },
    )

    assert response.status_code == 200
    assert 'class="problem-box status-solved selected"' in response.text


def test_index_shows_group_level_stats_next_to_dataset_label(tmp_path: Path) -> None:
    data_root, problem_path, outputs_root = _prepare_fixture_files(tmp_path)
    client = TestClient(app)

    response = client.get(
        "/",
        params={
            "data_root": str(data_root),
            "problem_file": str(problem_path),
            "result_roots": str(outputs_root),
        },
    )

    assert response.status_code == 200
    assert "Numeral (1)" in response.text
    assert "Solved 1" in response.text
    assert "Unsolved 0" in response.text


def _prepare_fixture_files(tmp_path: Path) -> tuple[Path, Path, Path]:
    data_root = tmp_path / "data"
    data_root.mkdir()
    problem_path = data_root / "train.csv"
    outputs_root = tmp_path / "outputs"
    outputs_root.mkdir()
    eval_root = outputs_root / "eval"
    eval_root.mkdir()

    problem_path.write_text(
        (
            "id,prompt,answer\n"
            "0001,In Alice's Wonderland numbers are secretly converted into a different numeral system.,42\n"
            "0002,In Alice's Wonderland a secret unit conversion is applied to measurements.,17.50\n"
        ),
        encoding="utf-8",
    )

    result_parent = eval_root / "001_solver_a"
    result_parent.mkdir()
    primary_result_path = result_parent / "results.jsonl"
    primary_result_path.write_text(
        "\n".join(
            [
                json.dumps({"id": "0001", "solver": "solver_a", "prediction": "42", "raw_output": "42"}),
                json.dumps({"id": "0002", "solver": "solver_a", "prediction": "17.49", "raw_output": "17.49"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (result_parent / "summary.csv").write_text("solver,accuracy\nsolver_a,0.5\n", encoding="utf-8")
    (result_parent / "metadata.json").write_text(
        json.dumps({"problem_file": "train.csv"}) + "\n",
        encoding="utf-8",
    )

    comparison_parent = eval_root / "002_solver_b"
    comparison_parent.mkdir()
    comparison_result_path = comparison_parent / "results.jsonl"
    comparison_result_path.write_text(
        "\n".join(
            [
                json.dumps({"id": "0001", "solver": "solver_b", "prediction": "41", "raw_output": "\\boxed{41}"}),
                json.dumps({"id": "0002", "solver": "solver_b", "prediction": "17.50", "raw_output": "\\boxed{17.50}"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (comparison_parent / "summary.csv").write_text("solver,accuracy\nsolver_b,0.5\n", encoding="utf-8")
    (comparison_parent / "metadata.json").write_text(
        json.dumps({"problem_file": "train.csv"}) + "\n",
        encoding="utf-8",
    )

    secondary_parent = eval_root / "003_solver_c"
    secondary_parent.mkdir()
    secondary_result_path = secondary_parent / "results.jsonl"
    secondary_result_path.write_text(
        "\n".join(
            [
                json.dumps({"id": "0001", "solver": "solver_c", "prediction": "42", "raw_output": "\\boxed{42}"}),
                json.dumps({"id": "0002", "solver": "solver_c", "prediction": "17.40", "raw_output": "\\boxed{17.40}"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (secondary_parent / "summary.csv").write_text("solver,accuracy\nsolver_c,0.5\n", encoding="utf-8")
    (secondary_parent / "metadata.json").write_text(
        json.dumps({"problem_file": "train.csv"}) + "\n",
        encoding="utf-8",
    )
    return data_root, problem_path, outputs_root


def _build_test_request(path: str) -> Request:
    return Request(
        {
            "type": "http",
            "method": "GET",
            "path": path,
            "headers": [],
            "query_string": b"",
            "client": ("testclient", 50000),
            "server": ("testserver", 80),
            "scheme": "http",
            "root_path": "",
            "http_version": "1.1",
        }
    )


def _prepare_equation_transformation_subtype_fixture_files(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    data_root = tmp_path / "data"
    data_root.mkdir()
    problem_path = data_root / "equation_transformation.jsonl"
    outputs_root = tmp_path / "outputs"
    outputs_root.mkdir()
    eval_root = outputs_root / "eval"
    eval_root.mkdir()

    problem_rows = [
        {
            "id": "0001",
            "prompt": (
                "In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:\n"
                "93'85 = 178\n"
                "72&34 = 2447\n"
                "17-77 = 9\n"
                "41'71 = 112\n"
                "Now, determine the result for: 26+35\n"
            ),
            "answer": "61",
        },
        {
            "id": "0002",
            "prompt": (
                "In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:\n"
                "93'85 = 178\n"
                "72&34 = 2447\n"
                "17-77 = 9\n"
                "41'71 = 112\n"
                "Now, determine the result for: 26'35\n"
            ),
            "answer": "61",
        },
        {
            "id": "0003",
            "prompt": (
                "In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:\n"
                '%|*"| = %|"|\n'
                r"\(*[^ = \([^" "\n"
                "(%+[@ = (%[@\n"
                "|[*([ = |([[\n"
                "[^-[( = -^\n"
                r"Now, determine the result for: \(#[@" "\n"
            ),
            "answer": r"\([#",
        },
        {
            "id": "0004",
            "prompt": (
                "In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:\n"
                '%|*"| = %|"|\n'
                r"\(*[^ = \([^" "\n"
                "(%+[@ = (%[@\n"
                "|[*([ = |([[\n"
                "[^-[( = -^\n"
                r"Now, determine the result for: \(*[#" "\n"
            ),
            "answer": r"\([#",
        },
    ]
    problem_path.write_text("\n".join(json.dumps(row) for row in problem_rows) + "\n", encoding="utf-8")

    result_dir = eval_root / "027_equation_transformation_subtype"
    result_dir.mkdir()
    (result_dir / "results.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "id": "0001",
                        "solver": "027_equation_transformation_subtype",
                        "prediction": "61",
                        "raw_output": "\\boxed{61}",
                    }
                ),
                json.dumps(
                    {
                        "id": "0002",
                        "solver": "027_equation_transformation_subtype",
                        "prediction": "61",
                        "raw_output": "\\boxed{61}",
                    }
                ),
                json.dumps(
                    {
                        "id": "0003",
                        "solver": "027_equation_transformation_subtype",
                        "prediction": r"\([#",
                        "raw_output": r"\boxed{\([#}",
                    }
                ),
                json.dumps(
                    {
                        "id": "0004",
                        "solver": "027_equation_transformation_subtype",
                        "prediction": r"\([#",
                        "raw_output": r"\boxed{\([#}",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (result_dir / "metadata.json").write_text(
        json.dumps({"problem_file": str(problem_path)}) + "\n",
        encoding="utf-8",
    )
    return data_root, problem_path, outputs_root, result_dir


def _prepare_analyze_fixture_files(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    data_root = tmp_path / "data"
    data_root.mkdir()
    problem_path = data_root / "train.csv"
    outputs_root = tmp_path / "outputs"
    outputs_root.mkdir()
    eval_root = outputs_root / "eval"
    eval_root.mkdir()

    problem_path.write_text(
        (
            "id,prompt,answer\n"
            "0001,In Alice's Wonderland numbers are secretly converted into a different numeral system.,42\n"
            "0002,In Alice's Wonderland a secret unit conversion is applied to measurements.,17.50\n"
            "0003,In Alice's Wonderland secret encryption rules are used on text.,cat imagines book\n"
        ),
        encoding="utf-8",
    )

    result_dir = eval_root / "010_analyze_solver"
    result_dir.mkdir()
    raw_dir = result_dir / "raw"
    raw_dir.mkdir()

    (raw_dir / "0001.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"token_index": 0, "segment": "completion", "token_id": 11, "text": r"\boxed", "logprob": -0.1}),
                json.dumps({"token_index": 1, "segment": "completion", "token_id": 12, "text": "{42}", "logprob": -0.8}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (raw_dir / "0002.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"token_index": 0, "segment": "completion", "token_id": 21, "text": r"\boxed", "logprob": -0.3}),
                json.dumps({"token_index": 1, "segment": "completion", "token_id": 22, "text": "{17.49}", "logprob": -4.0}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (raw_dir / "0003.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"token_index": 0, "segment": "completion", "token_id": 31, "text": "cat", "logprob": -0.05}),
                json.dumps({"token_index": 1, "segment": "completion", "token_id": 32, "text": " imagines", "logprob": -0.2}),
                json.dumps({"token_index": 2, "segment": "completion", "token_id": 33, "text": " book", "logprob": -0.15}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    (result_dir / "results.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "id": "0001",
                        "solver": "010_analyze_solver",
                        "prediction": "42",
                        "raw_output": "\\boxed{42}",
                        "completion_token_count": 2,
                        "completion_avg_logprob": -0.45,
                        "completion_min_logprob": -0.8,
                        "raw_trace_path": "raw/0001.jsonl",
                    }
                ),
                json.dumps(
                    {
                        "id": "0002",
                        "solver": "010_analyze_solver",
                        "prediction": "17.49",
                        "raw_output": "\\boxed{17.49}",
                        "completion_token_count": 2,
                        "completion_avg_logprob": -2.15,
                        "completion_min_logprob": -4.0,
                        "raw_trace_path": "raw/0002.jsonl",
                    }
                ),
                json.dumps(
                    {
                        "id": "0003",
                        "solver": "010_analyze_solver",
                        "prediction": "cat imagines book",
                        "raw_output": "cat imagines book",
                        "completion_token_count": 3,
                        "completion_avg_logprob": -0.1333,
                        "completion_min_logprob": -0.2,
                        "raw_trace_path": "raw/0003.jsonl",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (result_dir / "metadata.json").write_text(
        json.dumps({"problem_file": "train.csv"}) + "\n",
        encoding="utf-8",
    )

    return data_root, problem_path, outputs_root, result_dir


def _prepare_analyze_limit_fixture_files(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    data_root = tmp_path / "data"
    data_root.mkdir()
    problem_path = data_root / "train.csv"
    outputs_root = tmp_path / "outputs"
    outputs_root.mkdir()
    eval_root = outputs_root / "eval"
    eval_root.mkdir()

    rows = ["id,prompt,answer"]
    for index in range(25):
        rows.append(
            f"{index:04d},In Alice's Wonderland numbers are secretly converted into a different numeral system.,{index}"
        )
    problem_path.write_text("\n".join(rows) + "\n", encoding="utf-8")

    result_dir = eval_root / "011_analyze_limit_solver"
    result_dir.mkdir()
    result_lines: list[str] = []
    for index in range(25):
        min_logprob = -5.0 + index * 0.2
        avg_logprob = min_logprob + 0.1
        result_lines.append(
            json.dumps(
                {
                    "id": f"{index:04d}",
                    "solver": "011_analyze_limit_solver",
                    "prediction": str(index),
                    "raw_output": f"\\\\boxed{{{index}}}",
                    "completion_token_count": 1,
                    "completion_avg_logprob": avg_logprob,
                    "completion_min_logprob": min_logprob,
                }
            )
        )
    (result_dir / "results.jsonl").write_text("\n".join(result_lines) + "\n", encoding="utf-8")
    (result_dir / "metadata.json").write_text(
        json.dumps({"problem_file": "train.csv"}) + "\n",
        encoding="utf-8",
    )

    return data_root, problem_path, outputs_root, result_dir


def _prepare_nested_eval_fixture_files(
    tmp_path: Path,
    *,
    include_extra_train_rows: bool = False,
) -> tuple[Path, Path, Path, Path]:
    data_root = tmp_path / "data"
    data_root.mkdir()
    problem_path = data_root / "train.csv"
    outputs_root = tmp_path / "outputs"
    experiment_root = outputs_root / "sft" / "002_unsloth_from_001"
    bit_root = experiment_root / "eval" / "bit_manipulation"
    numeral_root = experiment_root / "eval" / "numeral_system"
    bit_root.mkdir(parents=True)
    numeral_root.mkdir(parents=True)

    rows = [
        "id,prompt,answer",
        "0001,In Alice's Wonderland a secret bit manipulation rule transforms 8-bit binary numbers.,10101010",
        "0002,In Alice's Wonderland numbers are secretly converted into a different numeral system.,LI",
    ]
    if include_extra_train_rows:
        rows.extend(
            [
                "0003,In Alice's Wonderland, secret encryption rules are used on text.,cat imagines book",
                "0004,In Alice's Wonderland, a secret gravity rule transforms falling objects.,42",
            ]
        )
    problem_path.write_text("\n".join(rows) + "\n", encoding="utf-8")

    (bit_root / "results.jsonl").write_text(
        json.dumps(
            {
                "id": "0001",
                "solver": "002_unsloth_from_001",
                "prediction": "10101010",
                "raw_output": "\\boxed{10101010}",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    bit_problem_path = experiment_root / "eval_inputs" / "current_val" / "bit_manipulation.jsonl"
    bit_problem_path.parent.mkdir(parents=True, exist_ok=True)
    bit_problem_path.write_text(
        json.dumps(
            {
                "id": "0001",
                "prompt": "In Alice's Wonderland a secret bit manipulation rule transforms 8-bit binary numbers.",
                "answer": "10101010",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (bit_root / "metadata.json").write_text(
        json.dumps({"problem_file": str(bit_problem_path), "num_problems": 1}) + "\n",
        encoding="utf-8",
    )
    (numeral_root / "results.jsonl").write_text(
        json.dumps(
            {
                "id": "0002",
                "solver": "002_unsloth_from_001",
                "prediction": "LI",
                "raw_output": "\\boxed{LI}",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    numeral_problem_path = experiment_root / "eval_inputs" / "current_val" / "numeral_system.jsonl"
    numeral_problem_path.write_text(
        json.dumps(
            {
                "id": "0002",
                "prompt": "In Alice's Wonderland numbers are secretly converted into a different numeral system.",
                "answer": "LI",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (numeral_root / "metadata.json").write_text(
        json.dumps({"problem_file": str(numeral_problem_path), "num_problems": 1}) + "\n",
        encoding="utf-8",
    )

    return data_root, problem_path, outputs_root, experiment_root


def _prepare_single_family_eval_scope_fixture_files(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    data_root = tmp_path / "data"
    data_root.mkdir()
    problem_path = data_root / "train.csv"
    outputs_root = tmp_path / "outputs"
    experiment_root = outputs_root / "sft" / "003_answer_only_text_cipher_from_002"
    eval_root = experiment_root / "eval"
    eval_input_root = experiment_root / "eval_inputs" / "current_val"
    eval_root.mkdir(parents=True)
    eval_input_root.mkdir(parents=True)

    problem_path.write_text(
        (
            "id,prompt,answer\n"
            "0001,In Alice's Wonderland numbers are secretly converted into a different numeral system.,LI\n"
            "0002,In Alice's Wonderland, secret encryption rules are used on text.,cat imagines book\n"
            "0003,In Alice's Wonderland, secret encryption rules are used on text.,the dark princess imagines\n"
            "0004,In Alice's Wonderland, a secret gravity rule transforms falling objects.,42\n"
        ),
        encoding="utf-8",
    )

    subset_problem_path = eval_input_root / "text_cipher.jsonl"
    subset_problem_path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "id": "0002",
                        "prompt": "In Alice's Wonderland, secret encryption rules are used on text.",
                        "answer": "cat imagines book",
                    }
                ),
                json.dumps(
                    {
                        "id": "0003",
                        "prompt": "In Alice's Wonderland, secret encryption rules are used on text.",
                        "answer": "the dark princess imagines",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (eval_root / "results.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "id": "0002",
                        "solver": "003_answer_only_text_cipher_from_002",
                        "prediction": "cat imagines book",
                        "raw_output": "\\boxed{cat imagines book}",
                    }
                ),
                json.dumps(
                    {
                        "id": "0003",
                        "solver": "003_answer_only_text_cipher_from_002",
                        "prediction": "the dark princess imagines",
                        "raw_output": "\\boxed{the dark princess imagines}",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (eval_root / "metadata.json").write_text(
        json.dumps({"problem_file": str(subset_problem_path), "num_problems": 2}) + "\n",
        encoding="utf-8",
    )

    return data_root, problem_path, outputs_root, experiment_root


def _prepare_sft_corpus_fixture_files(tmp_path: Path, *, num_rows: int) -> tuple[Path, Path, Path, Path]:
    data_root = tmp_path / "data"
    data_root.mkdir()
    problem_path = data_root / "train.csv"
    outputs_root = tmp_path / "outputs"
    experiment_root = outputs_root / "sft" / "020_corpus_demo"
    eval_root = experiment_root / "eval"
    eval_input_root = experiment_root / "eval_inputs" / "current_val"
    train_root = tmp_path / "generated" / "020_corpus_demo" / "train"
    eval_root.mkdir(parents=True)
    eval_input_root.mkdir(parents=True)
    train_root.mkdir(parents=True)

    problem_rows = ["id,prompt,answer"]
    eval_problem_records: list[dict[str, str]] = []
    train_records: list[dict[str, object]] = []
    result_lines: list[str] = []
    for index in range(num_rows):
        prompt = (
            "In Alice's Wonderland, secret encryption rules are used on text. "
            f"Example pattern {index}."
        )
        answer = f"decoded answer {index}"
        problem_rows.append(f"{index:04d},\"{prompt}\",\"{answer}\"")
        train_records.append(
            {
                "sample_id": f"train_{index:04d}",
                "problem_type": "text_cipher",
                "messages": [
                    {"role": "user", "content": prompt},
                    {
                        "role": "assistant",
                        "reasoning_content": f"cipher reasoning {index}",
                        "content": f"\\\\boxed{{decoded answer {index}}}",
                    },
                ],
                "metadata": {
                    "source_id": f"{index:04d}",
                    "template": "structured_reasoning_en_v1",
                },
            }
        )
        if index < min(num_rows, 5):
            eval_problem_records.append(
                {
                    "id": f"{index:04d}",
                    "prompt": prompt,
                    "answer": answer,
                }
            )
            result_lines.append(
                json.dumps(
                    {
                        "id": f"{index:04d}",
                        "solver": "020_corpus_demo",
                        "prediction": answer,
                        "raw_output": f"\\\\boxed{{{answer}}}",
                    }
                )
            )

    problem_path.write_text("\n".join(problem_rows) + "\n", encoding="utf-8")
    train_path = train_root / "text_cipher.jsonl"
    train_path.write_text("\n".join(json.dumps(record) for record in train_records) + "\n", encoding="utf-8")
    subset_problem_path = eval_input_root / "text_cipher.jsonl"
    subset_problem_path.write_text(
        "\n".join(json.dumps(record) for record in eval_problem_records) + "\n",
        encoding="utf-8",
    )
    (eval_root / "results.jsonl").write_text("\n".join(result_lines) + "\n", encoding="utf-8")
    (eval_root / "metadata.json").write_text(
        json.dumps({"problem_file": str(subset_problem_path), "num_problems": len(eval_problem_records)}) + "\n",
        encoding="utf-8",
    )
    (experiment_root / "run_metadata.json").write_text(
        json.dumps(
            {
                "train_files": [str(train_path)],
                "train_dataset_names": ["text_cipher"],
                "source_files": [],
                "source_dataset_names": [],
            }
        ),
        encoding="utf-8",
    )
    (experiment_root / "resolved_config.yaml").write_text(
        "experiment_name: 020_corpus_demo\ntrainer:\n  max_length: 8192\n",
        encoding="utf-8",
    )

    return data_root, problem_path, outputs_root, experiment_root


def _prepare_sft_running_fixture_files(tmp_path: Path, *, num_rows: int) -> tuple[Path, Path, Path, Path]:
    data_root = tmp_path / "data"
    data_root.mkdir()
    problem_path = data_root / "train.csv"
    outputs_root = tmp_path / "outputs"
    experiment_root = outputs_root / "sft" / "022_running_only"
    train_root = tmp_path / "generated" / "022_running_only" / "train"
    experiment_root.mkdir(parents=True)
    train_root.mkdir(parents=True)

    problem_rows = ["id,prompt,answer"]
    train_records: list[dict[str, object]] = []
    for index in range(num_rows):
        prompt = f"In Alice's Wonderland, secret encryption rules are used on text. Running pattern {index}."
        answer = f"running answer {index}"
        problem_rows.append(f"{index:04d},\"{prompt}\",\"{answer}\"")
        train_records.append(
            {
                "sample_id": f"train_{index:04d}",
                "problem_type": "text_cipher",
                "messages": [
                    {"role": "user", "content": prompt},
                    {
                        "role": "assistant",
                        "reasoning_content": f"running reasoning {index}",
                        "content": f"\\\\boxed{{running answer {index}}}",
                    },
                ],
                "metadata": {
                    "source_id": f"{index:04d}",
                    "template": "structured_reasoning_en_v1",
                },
            }
        )

    problem_path.write_text("\n".join(problem_rows) + "\n", encoding="utf-8")
    train_path = train_root / "text_cipher.jsonl"
    train_path.write_text("\n".join(json.dumps(record) for record in train_records) + "\n", encoding="utf-8")
    (experiment_root / "run_metadata.json").write_text(
        json.dumps(
            {
                "train_files": [str(train_path)],
                "train_dataset_names": ["text_cipher"],
                "source_files": [],
                "source_dataset_names": [],
            }
        ),
        encoding="utf-8",
    )
    (experiment_root / "resolved_config.yaml").write_text(
        "experiment_name: 022_running_only\ntrainer:\n  max_length: 8192\n",
        encoding="utf-8",
    )

    return data_root, problem_path, outputs_root, experiment_root


def _prepare_sft_config_only_fixture_files(tmp_path: Path, *, num_rows: int) -> tuple[Path, Path, Path, Path]:
    data_root = tmp_path / "data"
    data_root.mkdir()
    problem_path = data_root / "train.csv"
    outputs_root = tmp_path / "outputs"
    experiment_root = outputs_root / "sft" / "041_config_only"
    train_root = tmp_path / "generated" / "041_config_only" / "train"
    experiment_root.mkdir(parents=True)
    train_root.mkdir(parents=True)

    problem_rows = ["id,prompt,answer"]
    train_records: list[dict[str, object]] = []
    for index in range(num_rows):
        prompt = f"In Alice's Wonderland, secret encryption rules are used on text. Config-only pattern {index}."
        answer = f"config-only answer {index}"
        problem_rows.append(f"{index:04d},\"{prompt}\",\"{answer}\"")
        train_records.append(
            {
                "sample_id": f"train_{index:04d}",
                "problem_type": "text_cipher",
                "messages": [
                    {"role": "user", "content": prompt},
                    {
                        "role": "assistant",
                        "reasoning_content": f"config-only reasoning {index}",
                        "content": f"\\\\boxed{{config-only answer {index}}}",
                    },
                ],
                "metadata": {
                    "source_id": f"{index:04d}",
                    "template": "structured_reasoning_en_v1",
                },
            }
        )

    problem_path.write_text("\n".join(problem_rows) + "\n", encoding="utf-8")
    train_path = train_root / "text_cipher.jsonl"
    train_path.write_text("\n".join(json.dumps(record) for record in train_records) + "\n", encoding="utf-8")
    (experiment_root / "resolved_config.yaml").write_text(
        (
            "experiment_name: 041_config_only\n"
            "data:\n"
            f"  train_dir: {train_root}\n"
            "  train_file: null\n"
            "  source_dir: null\n"
            "  subset_names:\n"
            "    - text_cipher\n"
            "trainer:\n"
            "  max_length: 8192\n"
        ),
        encoding="utf-8",
    )

    return data_root, problem_path, outputs_root, experiment_root


def _prepare_equation_transformation_corpus_fixture_files(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    data_root = tmp_path / "data"
    data_root.mkdir()
    problem_path = data_root / "equation_transformation.jsonl"
    outputs_root = tmp_path / "outputs"
    experiment_root = outputs_root / "sft" / "021_equation_transformation_corpus"
    eval_root = experiment_root / "eval"
    eval_input_root = experiment_root / "eval_inputs" / "current_val"
    train_root = tmp_path / "generated" / "021_equation_transformation_corpus" / "train"
    eval_root.mkdir(parents=True)
    eval_input_root.mkdir(parents=True)
    train_root.mkdir(parents=True)

    problem_rows = [
        {
            "id": "0001",
            "prompt": (
                "In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:\n"
                "93'85 = 178\n"
                "72&34 = 2447\n"
                "17-77 = 9\n"
                "41'71 = 112\n"
                "Now, determine the result for: 26+35\n"
            ),
            "answer": "61",
        },
        {
            "id": "0002",
            "prompt": (
                "In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:\n"
                "93'85 = 178\n"
                "72&34 = 2447\n"
                "17-77 = 9\n"
                "41'71 = 112\n"
                "Now, determine the result for: 26'35\n"
            ),
            "answer": "61",
        },
        {
            "id": "0003",
            "prompt": (
                "In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:\n"
                '%|*"| = %|"|\n'
                r"\(*[^ = \([^" "\n"
                "(%+[@ = (%[@\n"
                "|[*([ = |([[\n"
                "[^-[( = -^\n"
                r"Now, determine the result for: \(#[@" "\n"
            ),
            "answer": r"\([#",
        },
        {
            "id": "0004",
            "prompt": (
                "In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:\n"
                '%|*"| = %|"|\n'
                r"\(*[^ = \([^" "\n"
                "(%+[@ = (%[@\n"
                "|[*([ = |([[\n"
                "[^-[( = -^\n"
                r"Now, determine the result for: \(*[#" "\n"
            ),
            "answer": r"\([#",
        },
    ]
    problem_path.write_text("\n".join(json.dumps(row) for row in problem_rows) + "\n", encoding="utf-8")

    train_records = [
        {
            "sample_id": "train_0001",
            "problem_type": "equation_transformation",
            "messages": [
                {"role": "user", "content": problem_rows[0]["prompt"]},
                {
                    "role": "assistant",
                    "reasoning_content": "numeric reasoning",
                    "content": "\\boxed{61}",
                },
            ],
            "metadata": {"source_id": "0001", "template": "structured_reasoning_en_v1"},
        },
        {
            "sample_id": "train_0002",
            "problem_type": "equation_transformation",
            "messages": [
                {"role": "user", "content": problem_rows[1]["prompt"]},
                {
                    "role": "assistant",
                    "reasoning_content": "numeric reasoning reuse",
                    "content": "\\boxed{61}",
                },
            ],
            "metadata": {"source_id": "0002", "template": "structured_reasoning_en_v1"},
        },
        {
            "sample_id": "train_0003",
            "problem_type": "equation_transformation",
            "messages": [
                {"role": "user", "content": problem_rows[2]["prompt"]},
                {
                    "role": "assistant",
                    "reasoning_content": "symbol guess reasoning",
                    "content": r"\boxed{\([#}",
                },
            ],
            "metadata": {"source_id": "0003", "template": "structured_reasoning_en_v1"},
        },
        {
            "sample_id": "train_0004",
            "problem_type": "equation_transformation",
            "messages": [
                {"role": "user", "content": problem_rows[3]["prompt"]},
                {
                    "role": "assistant",
                    "reasoning_content": "symbol deduce reasoning",
                    "content": r"\boxed{\([#}",
                },
            ],
            "metadata": {"source_id": "0004", "template": "structured_reasoning_en_v1"},
        },
    ]
    train_path = train_root / "equation_transformation.jsonl"
    train_path.write_text("\n".join(json.dumps(record) for record in train_records) + "\n", encoding="utf-8")
    subset_problem_path = eval_input_root / "equation_transformation.jsonl"
    subset_problem_path.write_text("\n".join(json.dumps(row) for row in problem_rows) + "\n", encoding="utf-8")
    (eval_root / "results.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "id": "0001",
                        "solver": "021_equation_transformation_corpus",
                        "prediction": "61",
                        "raw_output": "\\boxed{61}",
                    }
                ),
                json.dumps(
                    {
                        "id": "0002",
                        "solver": "021_equation_transformation_corpus",
                        "prediction": "61",
                        "raw_output": "\\boxed{61}",
                    }
                ),
                json.dumps(
                    {
                        "id": "0003",
                        "solver": "021_equation_transformation_corpus",
                        "prediction": r"\([#",
                        "raw_output": r"\boxed{\([#}",
                    }
                ),
                json.dumps(
                    {
                        "id": "0004",
                        "solver": "021_equation_transformation_corpus",
                        "prediction": r"\([#",
                        "raw_output": r"\boxed{\([#}",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (eval_root / "metadata.json").write_text(
        json.dumps({"problem_file": str(subset_problem_path), "num_problems": 4}) + "\n",
        encoding="utf-8",
    )
    (experiment_root / "run_metadata.json").write_text(
        json.dumps(
            {
                "train_files": [str(train_path)],
                "train_dataset_names": ["equation_transformation"],
                "source_files": [],
                "source_dataset_names": [],
            }
        ),
        encoding="utf-8",
    )

    return data_root, problem_path, outputs_root, experiment_root


def _prepare_trace_fixture_files(tmp_path: Path) -> Path:
    trace_root = tmp_path / "docs" / "trace"
    trace_root.mkdir(parents=True)
    (trace_root / "2026-04-24-01-demo-trace-a.md").write_text(
        (
            "---\n"
            "trace_version: 1\n"
            "trace_id: 2026-04-24-01-demo-trace-a\n"
            "sample_id: trace_a\n"
            "variant_label: Demo Trace A\n"
            "---\n\n"
            "# Demo Trace A\n\n"
            "## Prompt\n\n"
            "```trace-prompt\n"
            "shared prompt line\n"
            "```\n\n"
            "## Trace\n\n"
            "```trace-body\n"
            "shared trace line 00\n"
            "shared trace line 01\n"
            "shared trace line 02\n"
            "shared trace line 03\n"
            "trace only in a\n"
            "shared trace line 05\n"
            "shared trace line 06\n"
            "shared trace line 07\n"
            "shared trace line 08\n"
            "shared trace line 09\n"
            "```\n"
        ),
        encoding="utf-8",
    )
    (trace_root / "2026-04-24-02-demo-trace-b.md").write_text(
        (
            "---\n"
            "trace_version: 1\n"
            "trace_id: 2026-04-24-02-demo-trace-b\n"
            "sample_id: trace_b\n"
            "variant_label: Demo Trace B\n"
            "---\n\n"
            "# Demo Trace B\n\n"
            "## Prompt\n\n"
            "```trace-prompt\n"
            "shared prompt line\n"
            "```\n\n"
            "## Trace\n\n"
            "```trace-body\n"
            "shared trace line 00\n"
            "shared trace line 01\n"
            "shared trace line 02\n"
            "shared trace line 03\n"
            "trace only in b\n"
            "shared trace line 05\n"
            "shared trace line 06\n"
            "shared trace line 07\n"
            "shared trace line 08\n"
            "shared trace line 09\n"
            "```\n"
        ),
        encoding="utf-8",
    )
    return trace_root
