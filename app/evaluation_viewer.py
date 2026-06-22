from __future__ import annotations

import difflib
import hashlib
import json
from pathlib import Path
from urllib.parse import urlencode

import pandas as pd
import yaml
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from nvidia_nemotron_model_reasoning_challenge.tokenizer_count import (
    DEFAULT_CONTEXT_LIMIT,
    DEFAULT_NEMOTRON_TOKENIZER,
    count_text_tokens,
    tokenize_text,
)
from nvidia_nemotron_model_reasoning_challenge.viewer_data import (
    build_baseline_compare_problem_frame,
    build_baseline_compare_summary,
    build_problem_status_frame,
    build_solver_summary,
    collapse_result_frame_to_experiment,
    collapse_result_frame_to_problem,
    discover_problem_files,
    discover_result_directories,
    load_problem_frame,
    load_result_frame,
    load_sft_corpus_frame,
    paginate_frame,
    resolve_problem_files_from_results,
    resolve_result_files,
    resolve_sft_resolved_config_path,
    resolve_sft_run_metadata_path,
)

APP_DIR = Path(__file__).resolve().parent
REPO_ROOT = APP_DIR.parent
TEMPLATE_DIR = APP_DIR / "templates"
DEFAULT_DATA_ROOT = "data"
DEFAULT_RESULT_ROOTS = "outputs"
DEFAULT_PAGE_SIZE = 20
COMPARE_RESULT_DIRS_QUERY = Query(default_factory=list)
VIEWER_TOKEN_COUNT_CACHE_FILENAME = "viewer_token_counts.json"
VIEWER_TOKEN_COUNT_CACHE_VERSION = 1
TRACE_DIRECTORY = Path("docs") / "trace"
PUZZLE_ORDER = [
    "bit_manipulation",
    "physics_gravity",
    "unit_conversion",
    "text_cipher",
    "numeral_system",
    "equation_transformation",
    "other",
]
PUZZLE_META = {
    "bit_manipulation": {"label": "Bit Manipulation", "badge_class": "badge-bit"},
    "physics_gravity": {"label": "Gravity", "badge_class": "badge-gravity"},
    "unit_conversion": {"label": "Unit Conversion", "badge_class": "badge-unit"},
    "text_cipher": {"label": "Cipher", "badge_class": "badge-cipher"},
    "numeral_system": {"label": "Numeral", "badge_class": "badge-numeral"},
    "equation_transformation": {"label": "Equation Transformation", "badge_class": "badge-symbol"},
    "other": {"label": "Other", "badge_class": "badge-other"},
}
PUZZLE_SUBTYPE_META = {
    "equation_transformation": {
        "numeric_guess": {"label": "Numeric Guess", "badge_class": "badge-subtype-numeric-guess"},
        "numeric_deduce": {"label": "Numeric Deduce", "badge_class": "badge-subtype-numeric-deduce"},
        "pure_symbol_guess": {"label": "Pure Symbol Guess", "badge_class": "badge-subtype-pure_symbol-guess"},
        "pure_symbol_deduce": {"label": "Pure Symbol Deduce", "badge_class": "badge-subtype-pure_symbol-deduce"},
    }
}
EQUATION_TRANSFORMATION_SUBTYPE_ORDER = [
    "numeric_guess",
    "numeric_deduce",
    "pure_symbol_guess",
    "pure_symbol_deduce",
    "",
]

templates = Jinja2Templates(directory=str(TEMPLATE_DIR))
app = FastAPI(title="NVIDIA Nemotron Reasoning Challenge Viewer")


class TokenizeRequest(BaseModel):
    """tokenizer API の入力 payload。"""

    text: str = ""


class ViewerTokenCountCache:
    """viewer 表示用の token 数 cache。"""

    def __init__(self, directory: Path | None) -> None:
        self.path = directory / VIEWER_TOKEN_COUNT_CACHE_FILENAME if directory is not None else None
        self.entries: dict[str, dict[str, int]] = {}
        self.dirty = False
        self._load()

    def get_count(self, text: str) -> int | None:
        cache_key = _build_token_cache_key(text)
        cached_entry = self.entries.get(cache_key)
        if cached_entry is not None:
            cached_count = _coerce_int(cached_entry.get("token_count"))
            if cached_count is not None:
                return cached_count

        try:
            token_count = count_text_tokens(text)
        except Exception:
            return None

        self.entries[cache_key] = {
            "token_count": token_count,
            "character_count": len(text),
        }
        self.dirty = True
        return token_count

    def save(self) -> None:
        if self.path is None or not self.dirty:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(
                json.dumps(
                    {
                        "version": VIEWER_TOKEN_COUNT_CACHE_VERSION,
                        "model_name": DEFAULT_NEMOTRON_TOKENIZER,
                        "entries": self.entries,
                    },
                    ensure_ascii=False,
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )
        except Exception:
            return

    def _load(self) -> None:
        if self.path is None or not self.path.exists():
            return
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            return
        if not isinstance(payload, dict) or payload.get("model_name") != DEFAULT_NEMOTRON_TOKENIZER:
            return
        raw_entries = payload.get("entries")
        if not isinstance(raw_entries, dict):
            return
        for key, value in raw_entries.items():
            if not isinstance(key, str) or not isinstance(value, dict):
                continue
            token_count = _coerce_int(value.get("token_count"))
            character_count = _coerce_int(value.get("character_count"))
            if token_count is None:
                continue
            self.entries[key] = {
                "token_count": token_count,
                "character_count": character_count if character_count is not None else 0,
            }


@app.get("/", response_class=HTMLResponse)
def index(
    request: Request,
    data_root: str = DEFAULT_DATA_ROOT,
    problem_file: str | None = None,
    result_roots: str = DEFAULT_RESULT_ROOTS,
    result_dir: str | None = None,
    compare_result_dirs: list[str] = COMPARE_RESULT_DIRS_QUERY,
    focus_result_dir: str | None = None,
    query: str = "",
    status: str = "all",
    view_mode: str = "grid",
    analyze_focus: str = "worst",
    page: str = "1",
    problem_id: str | None = None,
    corpus_id: str | None = None,
    trace_id: str | None = None,
    diff_trace_id: str | None = None,
) -> HTMLResponse:
    """一覧ページを描画する。"""

    context = _build_view_context(
        request=request,
        data_root=data_root,
        problem_file=problem_file,
        result_roots=result_roots,
        result_dir=result_dir,
        compare_result_dirs=compare_result_dirs,
        focus_result_dir=focus_result_dir,
        query=query,
        status_filter=status,
        view_mode=view_mode,
        analyze_focus=analyze_focus,
        page=page,
        problem_id=problem_id,
        corpus_id=corpus_id,
        trace_id=trace_id,
        diff_trace_id=diff_trace_id,
    )
    return templates.TemplateResponse(request=request, name="evaluation_viewer.html", context=context)


@app.post("/tokenize")
def tokenize(request: TokenizeRequest) -> dict[str, object]:
    """Nemotron tokenizer で入力 text を token 分解する。"""

    try:
        return tokenize_text(request.text)
    except Exception as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


@app.get("/problem-detail", response_class=HTMLResponse)
def problem_detail(
    request: Request,
    data_root: str = DEFAULT_DATA_ROOT,
    problem_file: str | None = None,
    result_roots: str = DEFAULT_RESULT_ROOTS,
    result_dir: str | None = None,
    compare_result_dirs: list[str] = COMPARE_RESULT_DIRS_QUERY,
    focus_result_dir: str | None = None,
    query: str = "",
    status: str = "all",
    view_mode: str = "grid",
    analyze_focus: str = "worst",
    page: str = "1",
    problem_id: str | None = None,
    corpus_id: str | None = None,
) -> HTMLResponse:
    """問題詳細パネルだけを描画する。"""

    context = _build_problem_detail_context(
        request=request,
        data_root=data_root,
        problem_file=problem_file,
        result_roots=result_roots,
        result_dir=result_dir,
        compare_result_dirs=compare_result_dirs,
        focus_result_dir=focus_result_dir,
        query=query,
        status_filter=status,
        view_mode=view_mode,
        analyze_focus=analyze_focus,
        page=page,
        problem_id=problem_id,
        corpus_id=corpus_id,
    )
    return templates.TemplateResponse(request=request, name="problem_detail.html", context=context)


@app.get("/corpus-detail", response_class=HTMLResponse)
def corpus_detail(
    request: Request,
    data_root: str = DEFAULT_DATA_ROOT,
    problem_file: str | None = None,
    result_roots: str = DEFAULT_RESULT_ROOTS,
    result_dir: str | None = None,
    query: str = "",
    view_mode: str = "corpus",
    page: str = "1",
    corpus_id: str | None = None,
) -> HTMLResponse:
    """corpus 詳細パネルだけを描画する。"""

    context = _build_corpus_detail_context(
        request=request,
        data_root=data_root,
        problem_file=problem_file,
        result_roots=result_roots,
        result_dir=result_dir,
        query=query,
        view_mode=view_mode,
        page=page,
        corpus_id=corpus_id,
    )
    return templates.TemplateResponse(request=request, name="corpus_detail.html", context=context)


def _build_problem_detail_context(
    request: Request,
    data_root: str,
    problem_file: str | None,
    result_roots: str,
    result_dir: str | None,
    compare_result_dirs: list[str],
    focus_result_dir: str | None,
    query: str,
    status_filter: str,
    view_mode: str,
    analyze_focus: str,
    page: str,
    problem_id: str | None,
    corpus_id: str | None,
) -> dict[str, object]:
    warnings: list[str] = []

    data_root_path = _resolve_user_path(data_root)
    requested_problem_path = _resolve_requested_problem_path(problem_file)
    result_root_paths = _parse_result_root_paths(result_roots)
    selected_result_directory = _resolve_detail_result_directory(result_root_paths, result_dir)
    selected_compare_directories = _resolve_requested_compare_result_paths(compare_result_dirs, selected_result_directory)
    selected_focus_directory = _select_focus_result_path(selected_compare_directories, focus_result_dir)
    sft_config = _build_sft_config_context(selected_result_directory)

    baseline_result_paths = resolve_result_files(selected_result_directory) if selected_result_directory is not None else []
    baseline_result_frame = _load_selected_result_frame(baseline_result_paths, warnings)
    compare_directory_entries = []
    for compare_directory in selected_compare_directories:
        compare_result_paths = resolve_result_files(compare_directory)
        compare_directory_entries.append(
            {
                "directory": compare_directory,
                "paths": compare_result_paths,
                "result_frame": _load_selected_result_frame(compare_result_paths, warnings),
            }
        )

    problem_scope_result_paths = baseline_result_paths
    problem_frame, _ = _resolve_problem_frame(
        data_root_path=data_root_path,
        requested_problem_path=requested_problem_path,
        selected_result_paths=problem_scope_result_paths,
        result_frame=baseline_result_frame,
        warnings=warnings,
    )

    detail = _build_problem_detail_lightweight(
        problem_frame=problem_frame,
        baseline_result_frame=baseline_result_frame,
        selected_result_directory=selected_result_directory,
        compare_directory_entries=compare_directory_entries,
        selected_focus_directory=selected_focus_directory,
        problem_id=problem_id,
    )
    return {
        "request": request,
        "detail": detail,
        "sft_config": sft_config,
    }


def _build_corpus_detail_context(
    request: Request,
    data_root: str,
    problem_file: str | None,
    result_roots: str,
    result_dir: str | None,
    query: str,
    view_mode: str,
    page: str,
    corpus_id: str | None,
) -> dict[str, object]:
    _ = (data_root, problem_file, result_roots, query, view_mode, page)
    result_root_paths = _parse_result_root_paths(result_roots)
    selected_result_directory = _resolve_detail_result_directory(result_root_paths, result_dir)
    corpus_frame = _safe_load_sft_corpus_frame(selected_result_directory)
    return {
        "request": request,
        "detail": _build_corpus_detail(corpus_frame, corpus_id),
        "sft_config": _build_sft_config_context(selected_result_directory),
    }


def _build_view_context(
    request: Request,
    data_root: str,
    problem_file: str | None,
    result_roots: str,
    result_dir: str | None,
    compare_result_dirs: list[str],
    focus_result_dir: str | None,
    query: str,
    status_filter: str,
    view_mode: str,
    analyze_focus: str,
    page: str,
    problem_id: str | None,
    corpus_id: str | None,
    trace_id: str | None = None,
    diff_trace_id: str | None = None,
) -> dict[str, object]:
    warnings: list[str] = []

    data_root_path = _resolve_user_path(data_root)
    requested_problem_path = _resolve_requested_problem_path(problem_file)

    result_root_paths = _parse_result_root_paths(result_roots)
    available_result_directories = discover_result_directories(result_root_paths)
    selected_result_directory = _select_result_path(available_result_directories, result_dir)
    selected_compare_directories = _select_compare_result_paths(
        available_result_directories,
        compare_result_dirs,
        selected_result_directory,
    )
    selected_focus_directory = _select_focus_result_path(selected_compare_directories, focus_result_dir)

    baseline_result_paths = resolve_result_files(selected_result_directory) if selected_result_directory is not None else []
    baseline_result_frame = _load_selected_result_frame(baseline_result_paths, warnings)
    compare_directory_entries = []
    for compare_directory in selected_compare_directories:
        compare_result_paths = resolve_result_files(compare_directory)
        compare_directory_entries.append(
            {
                "directory": compare_directory,
                "paths": compare_result_paths,
                "result_frame": _load_selected_result_frame(compare_result_paths, warnings),
            }
        )

    problem_scope_result_paths = baseline_result_paths
    problem_frame, problem_scope = _resolve_problem_frame(
        data_root_path=data_root_path,
        requested_problem_path=requested_problem_path,
        selected_result_paths=problem_scope_result_paths,
        result_frame=baseline_result_frame,
        warnings=warnings,
    )
    compare_mode = selected_result_directory is not None and bool(selected_compare_directories)
    normalized_status_filter = _normalize_status_filter(status_filter, compare_mode)
    available_corpus_frame = _empty_corpus_frame()
    if (
        selected_result_directory is not None
        and not compare_mode
        and (
            resolve_sft_run_metadata_path(selected_result_directory) is not None
            or resolve_sft_resolved_config_path(selected_result_directory) is not None
        )
    ):
        available_corpus_frame = _safe_load_sft_corpus_frame(selected_result_directory)
    corpus_enabled = not available_corpus_frame.empty
    normalized_view_mode = _normalize_view_mode(view_mode, compare_mode, corpus_enabled)
    normalized_analyze_focus = _normalize_analyze_focus(analyze_focus)
    normalized_page = _normalize_page(page)
    tokenizer_state = _build_tokenizer_state()
    sft_config = _build_sft_config_context(selected_result_directory)

    compare_summary_rows: list[dict[str, object]] = []
    if compare_mode and selected_focus_directory is not None and selected_result_directory is not None:
        baseline_label = _display_path(selected_result_directory)
        collapsed_frames = [collapse_result_frame_to_experiment(problem_frame, baseline_result_frame, baseline_label)]
        compare_labels: list[str] = []
        for entry in compare_directory_entries:
            compare_label = _display_path(entry["directory"])
            compare_labels.append(compare_label)
            collapsed_frames.append(
                collapse_result_frame_to_experiment(problem_frame, entry["result_frame"], compare_label)
            )
        result_frame = pd.concat(collapsed_frames, ignore_index=True) if collapsed_frames else _empty_result_frame()
        compare_status_frame = build_problem_status_frame(problem_frame, result_frame)
        focus_label = _display_path(selected_focus_directory)
        status_frame = build_baseline_compare_problem_frame(compare_status_frame, baseline_label, focus_label)
        compare_summary_frame = build_baseline_compare_summary(compare_status_frame, baseline_label, compare_labels)
        compare_summary_rows = _build_compare_summary_rows(compare_summary_frame, focus_label)
        solver_names = [baseline_label, focus_label, *[label for label in compare_labels if label != focus_label]]
    else:
        result_frame = baseline_result_frame
        summary_frame = build_solver_summary(problem_frame, result_frame)
        status_frame = build_problem_status_frame(problem_frame, result_frame)
        solver_names = _extract_solver_names(summary_frame, status_frame)

    filtered_status_frame = _filter_status_frame(status_frame, query, normalized_status_filter)
    selected_problem_id: str | None = None
    selected_corpus_id: str | None = None
    selected_trace_id: str | None = None
    selected_diff_trace_id: str | None = None
    problem_rows: list[dict[str, object]] = []
    analyze_rows: list[dict[str, object]] = []
    corpus_rows: list[dict[str, object]] = []
    corpus_output_token_sum_label = "-"
    trace_rows: list[dict[str, object]] = []
    overview_groups: list[dict[str, object]] = []
    detail = None
    corpus_detail = None
    trace_detail = None
    trace_diff = None
    page_state = _empty_page_state()
    page_links: list[dict[str, object]] = []

    if normalized_view_mode == "tokenizer":
        problem_count_total = len(status_frame)
        problem_count_filtered = 0
        problem_count_visible = 0
        filtered_accuracy_label = "-"
    elif normalized_view_mode == "trace":
        trace_entries = _load_trace_entries(REPO_ROOT / TRACE_DIRECTORY)
        selected_trace_id = _select_trace_id(trace_entries, trace_id)
        selected_diff_trace_id = _select_diff_trace_id(trace_entries, selected_trace_id, diff_trace_id)
        trace_rows = _build_trace_rows(
            trace_entries=trace_entries,
            selected_trace_id=selected_trace_id,
            selected_diff_trace_id=selected_diff_trace_id,
            data_root=data_root,
            requested_problem_path=requested_problem_path,
            result_roots=result_roots,
            selected_result_directory=selected_result_directory,
            selected_compare_directories=selected_compare_directories,
            selected_focus_directory=selected_focus_directory,
            query=query,
            status_filter=normalized_status_filter,
            analyze_focus=normalized_analyze_focus,
        )
        trace_detail = _build_trace_detail(trace_entries, selected_trace_id)
        trace_diff = _build_trace_diff(trace_entries, selected_trace_id, selected_diff_trace_id)
        problem_count_total = len(trace_entries)
        problem_count_filtered = len(trace_entries)
        problem_count_visible = len(trace_rows)
        filtered_accuracy_label = "-"
    elif normalized_view_mode == "corpus":
        corpus_frame = available_corpus_frame
        filtered_corpus_frame = _filter_corpus_frame(corpus_frame, query)
        paged_corpus_frame, page_state = paginate_frame(
            filtered_corpus_frame,
            page=normalized_page,
            page_size=DEFAULT_PAGE_SIZE,
        )
        selected_corpus_id = _select_corpus_id(paged_corpus_frame, corpus_id)
        corpus_rows = _build_corpus_rows(
            corpus_page_frame=paged_corpus_frame,
            selected_corpus_id=selected_corpus_id,
            data_root=data_root,
            requested_problem_path=requested_problem_path,
            result_roots=result_roots,
            selected_result_directory=selected_result_directory,
            query=query,
            current_page=page_state["page"],
        )
        token_count_cache = ViewerTokenCountCache(selected_result_directory)
        corpus_output_token_sum_label = _format_token_count_label(
            _sum_corpus_output_token_counts(corpus_frame, token_count_cache)
        )
        corpus_rows = _add_output_token_count_labels(
            rows=corpus_rows,
            token_count_cache=token_count_cache,
        )
        corpus_detail = _build_corpus_detail(filtered_corpus_frame, selected_corpus_id)
        page_links = _build_page_links(
            data_root=data_root,
            requested_problem_path=requested_problem_path,
            result_roots=result_roots,
            selected_result_directory=selected_result_directory,
            selected_compare_directories=[],
            selected_focus_directory=None,
            query=query,
            status_filter=normalized_status_filter,
            view_mode=normalized_view_mode,
            analyze_focus=normalized_analyze_focus,
            current_page=page_state["page"],
            page_count=page_state["page_count"],
            problem_id=None,
            corpus_id=selected_corpus_id,
        )
        problem_count_total = len(corpus_frame)
        problem_count_filtered = len(filtered_corpus_frame)
        problem_count_visible = len(corpus_rows)
        filtered_accuracy_label = "-"
    else:
        if normalized_view_mode == "analyze":
            analyze_frame = pd.DataFrame(
                _build_analyze_rows(
                    filtered_status_frame=filtered_status_frame,
                    result_frame=baseline_result_frame,
                    solver_names=solver_names,
                    analyze_focus=normalized_analyze_focus,
                )
            )
            paged_analyze_frame, page_state = paginate_frame(
                analyze_frame,
                page=normalized_page,
                page_size=DEFAULT_PAGE_SIZE,
            )
            selected_problem_id = _select_problem_id(paged_analyze_frame, problem_id)
            analyze_rows = _mark_selected_rows(
                rows=paged_analyze_frame.to_dict(orient="records"),
                selected_id=selected_problem_id,
                id_key="id",
            )
            analyze_rows = _add_output_token_count_labels(
                rows=analyze_rows,
                token_count_cache=ViewerTokenCountCache(selected_result_directory),
            )
            page_links = _build_page_links(
                data_root=data_root,
                requested_problem_path=requested_problem_path,
                result_roots=result_roots,
                selected_result_directory=selected_result_directory,
                selected_compare_directories=selected_compare_directories,
                selected_focus_directory=selected_focus_directory,
                query=query,
                status_filter=normalized_status_filter,
                view_mode=normalized_view_mode,
                analyze_focus=normalized_analyze_focus,
                current_page=page_state["page"],
                page_count=page_state["page_count"],
                problem_id=selected_problem_id,
                corpus_id=None,
            )
        else:
            selected_problem_id = _select_problem_id(filtered_status_frame, problem_id)
            problem_rows = _build_problem_rows(
                filtered_status_frame=filtered_status_frame,
                selected_problem_id=selected_problem_id,
            )
            overview_groups = _build_overview_groups(problem_rows)

        detail = _build_problem_detail(
            problem_frame=problem_frame,
            status_frame=status_frame,
            result_frame=result_frame,
            solver_names=solver_names,
            problem_id=selected_problem_id,
        )
        problem_count_total = len(status_frame)
        problem_count_filtered = len(filtered_status_frame)
        problem_count_visible = len(analyze_rows) if normalized_view_mode == "analyze" else len(problem_rows)
        filtered_accuracy_label = _format_optional_ratio(_compute_accuracy(filtered_status_frame))

    return {
        "request": request,
        "data_root_input": data_root,
        "problem_file_input": str(requested_problem_path) if requested_problem_path is not None else "",
        "result_roots_input": result_roots,
        "effective_problem_scope_label": problem_scope["label"],
        "effective_problem_scope_source": problem_scope["source"],
        "result_dir_options": [
            {
                "label": _display_path(path),
                "path": str(path),
                "selected": selected_result_directory is not None and path == selected_result_directory,
            }
            for path in available_result_directories
        ],
        "selected_result_dir": str(selected_result_directory) if selected_result_directory is not None else "",
        "compare_mode": compare_mode,
        "compare_result_dir_options": [
            {
                "label": _display_path(path),
                "path": str(path),
                "selected": path in selected_compare_directories,
            }
            for path in available_result_directories
            if selected_result_directory is None or path != selected_result_directory
        ],
        "selected_compare_result_dirs": [str(path) for path in selected_compare_directories],
        "focus_result_dir_options": [
            {
                "label": _display_path(path),
                "path": str(path),
                "selected": selected_focus_directory is not None and path == selected_focus_directory,
            }
            for path in selected_compare_directories
        ],
        "selected_focus_result_dir": str(selected_focus_directory) if selected_focus_directory is not None else "",
        "compare_summary_rows": compare_summary_rows,
        "solver_names": solver_names,
        "view_mode": normalized_view_mode,
        "active_workspace": _workspace_for_view_mode(normalized_view_mode),
        "corpus_enabled": corpus_enabled,
        "workspace_links": _build_workspace_links(
            selected_problem_id=selected_problem_id,
            data_root=data_root,
            requested_problem_path=requested_problem_path,
            result_roots=result_roots,
            selected_result_directory=selected_result_directory,
            selected_compare_directories=selected_compare_directories,
            selected_focus_directory=selected_focus_directory,
            query=query,
            status_filter=normalized_status_filter,
            view_mode=normalized_view_mode,
            analyze_focus=normalized_analyze_focus,
            trace_id=selected_trace_id,
            diff_trace_id=selected_diff_trace_id,
        ),
        "evaluation_view_links": _build_evaluation_view_links(
            selected_problem_id=selected_problem_id,
            data_root=data_root,
            requested_problem_path=requested_problem_path,
            result_roots=result_roots,
            selected_result_directory=selected_result_directory,
            selected_compare_directories=selected_compare_directories,
            selected_focus_directory=selected_focus_directory,
            query=query,
            status_filter=normalized_status_filter,
            view_mode=normalized_view_mode,
            analyze_focus=normalized_analyze_focus,
            compare_mode=compare_mode,
            corpus_enabled=corpus_enabled,
            corpus_id=selected_corpus_id,
        ),
        "analyze_focus": normalized_analyze_focus,
        "analyze_focus_options": _build_analyze_focus_options(),
        "page_state": page_state,
        "page_links": page_links,
        "problem_rows": problem_rows,
        "analyze_rows": analyze_rows,
        "corpus_rows": corpus_rows,
        "corpus_output_token_sum_label": corpus_output_token_sum_label,
        "trace_rows": trace_rows,
        "overview_groups": overview_groups,
        "problem_count_total": problem_count_total,
        "problem_count_filtered": problem_count_filtered,
        "problem_count_visible": problem_count_visible,
        "filtered_accuracy_label": filtered_accuracy_label,
        "query": query,
        "status_filter": normalized_status_filter,
        "status_options": _build_status_options(compare_mode),
        "selected_problem_id": selected_problem_id,
        "selected_corpus_id": selected_corpus_id,
        "selected_trace_id": selected_trace_id,
        "selected_diff_trace_id": selected_diff_trace_id,
        "tokenizer_state": tokenizer_state,
        "problem_link_state": _build_problem_link_state(
            data_root=data_root,
            requested_problem_path=requested_problem_path,
            result_roots=result_roots,
            selected_result_directory=selected_result_directory,
            selected_compare_directories=selected_compare_directories,
            selected_focus_directory=selected_focus_directory,
            query=query,
            status_filter=normalized_status_filter,
            view_mode=normalized_view_mode,
            analyze_focus=normalized_analyze_focus,
            current_page=page_state["page"] if normalized_view_mode == "analyze" else 1,
        ),
        "detail": detail,
        "corpus_detail": corpus_detail,
        "trace_detail": trace_detail,
        "trace_diff": trace_diff,
        "sft_config": sft_config,
    }


def _safe_load_problem_frame(problem_path: Path | None, warnings: list[str]) -> pd.DataFrame:
    if problem_path is None:
        return pd.DataFrame(columns=["id", "prompt", "answer", "puzzle_type", "puzzle_subtype"])
    try:
        return load_problem_frame(problem_path)
    except Exception as error:
        warnings.append(f"Failed to load problem file: {_display_path(problem_path)} ({error})")
        return pd.DataFrame(columns=["id", "prompt", "answer", "puzzle_type", "puzzle_subtype"])


def _safe_load_sft_corpus_frame(result_directory: Path | None) -> pd.DataFrame:
    if result_directory is None:
        return _empty_corpus_frame()
    try:
        return load_sft_corpus_frame(result_directory)
    except Exception:
        return _empty_corpus_frame()


def _build_sft_config_context(result_directory: Path | None) -> dict[str, str] | None:
    if result_directory is None:
        return None
    config_path = resolve_sft_resolved_config_path(result_directory)
    if config_path is None:
        return None
    try:
        config_text = config_path.read_text(encoding="utf-8").rstrip()
    except Exception:
        return None
    if not config_text:
        return None
    return {
        "path": _display_path(config_path),
        "text": config_text,
    }


def _empty_corpus_frame() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "corpus_id",
            "dataset_name",
            "corpus_index",
            "sample_id",
            "source_id",
            "problem_type",
            "problem_subtype",
            "prompt",
            "answer",
            "template",
            "assistant_reasoning",
            "assistant_answer",
        ]
    )


def _empty_page_state() -> dict[str, int]:
    return {
        "page": 1,
        "page_count": 1,
        "page_size": DEFAULT_PAGE_SIZE,
        "total_count": 0,
        "start_index": 0,
        "end_index": 0,
    }


def _empty_result_frame() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "id",
            "solver",
            "prediction",
            "raw_output",
            "answer",
            "is_correct",
            "completion_token_count",
            "completion_avg_logprob",
            "completion_min_logprob",
            "raw_trace_path",
            "source_path",
        ]
    )


def _load_selected_result_frame(result_paths: list[Path], warnings: list[str]) -> pd.DataFrame:
    if not result_paths:
        return _empty_result_frame()

    loaded_frames: list[pd.DataFrame] = []
    for result_path in result_paths:
        try:
            loaded_frames.append(load_result_frame(result_path))
        except Exception as error:
            warnings.append(f"Failed to load result file: {_display_path(result_path)} ({error})")

    if not loaded_frames:
        return _empty_result_frame()

    return pd.concat(loaded_frames, ignore_index=True)


def _resolve_problem_frame(
    data_root_path: Path,
    requested_problem_path: Path | None,
    selected_result_paths: list[Path],
    result_frame: pd.DataFrame,
    warnings: list[str],
) -> tuple[pd.DataFrame, dict[str, str]]:
    result_problem_paths = resolve_problem_files_from_results(selected_result_paths)
    if result_problem_paths:
        result_problem_frame = _load_problem_frame_union(result_problem_paths, warnings)
        if not result_problem_frame.empty:
            return result_problem_frame, {
                "source": "result_metadata",
                "label": _format_problem_scope_label(result_problem_paths),
            }

    selected_problem_path = requested_problem_path or _discover_default_problem_path(data_root_path)
    selected_problem_frame = _safe_load_problem_frame(selected_problem_path, warnings)
    return selected_problem_frame, {
        "source": "problem_file_fallback",
        "label": _display_path(selected_problem_path) if selected_problem_path is not None else "Problem file not found",
    }


def _load_problem_frame_union(problem_paths: list[Path], warnings: list[str]) -> pd.DataFrame:
    loaded_frames: list[pd.DataFrame] = []
    for problem_path in problem_paths:
        try:
            loaded_frames.append(load_problem_frame(problem_path))
        except Exception as error:
            warnings.append(f"Failed to load problem file: {_display_path(problem_path)} ({error})")

    if not loaded_frames:
        return pd.DataFrame(columns=["id", "prompt", "answer", "puzzle_type", "puzzle_subtype"])

    combined = pd.concat(loaded_frames, ignore_index=True)
    return combined.drop_duplicates(subset=["id"], keep="last").reset_index(drop=True)


def _format_problem_scope_label(problem_paths: list[Path]) -> str:
    if len(problem_paths) == 1:
        return _display_path(problem_paths[0])
    return f"Merged {len(problem_paths)} problem files from result metadata"


def _parse_result_root_paths(result_roots: str) -> list[Path]:
    parts = [part.strip() for chunk in result_roots.splitlines() for part in chunk.split(",")]
    cleaned_parts = [part for part in parts if part]
    if not cleaned_parts:
        cleaned_parts = [DEFAULT_RESULT_ROOTS]
    return [_resolve_user_path(part) for part in cleaned_parts]


def _resolve_requested_problem_path(selected_value: str | None) -> Path | None:
    if not selected_value:
        return None
    return _resolve_user_path(selected_value)


def _discover_default_problem_path(data_root_path: Path) -> Path | None:
    problem_paths = discover_problem_files(data_root_path)
    if not problem_paths:
        return None
    return problem_paths[0]


def _select_result_path(available_paths: list[Path], selected_value: str | None) -> Path | None:
    if not available_paths:
        return None
    if selected_value:
        resolved = _resolve_user_path(selected_value)
        for path in available_paths:
            if path == resolved:
                return path
    return available_paths[0]


def _select_compare_result_paths(
    available_paths: list[Path],
    selected_values: list[str],
    baseline_path: Path | None,
) -> list[Path]:
    selected_paths: list[Path] = []
    seen_paths: set[Path] = set()
    for selected_value in selected_values:
        if not selected_value:
            continue
        resolved = _resolve_user_path(selected_value)
        if baseline_path is not None and resolved == baseline_path:
            continue
        for path in available_paths:
            if path != resolved or path in seen_paths:
                continue
            selected_paths.append(path)
            seen_paths.add(path)
            break
    return selected_paths


def _select_focus_result_path(selected_compare_paths: list[Path], selected_value: str | None) -> Path | None:
    if not selected_compare_paths:
        return None
    if selected_value:
        resolved = _resolve_user_path(selected_value)
        for path in selected_compare_paths:
            if path == resolved:
                return path
    return selected_compare_paths[0]


def _resolve_detail_result_directory(result_root_paths: list[Path], selected_value: str | None) -> Path | None:
    if selected_value:
        return _resolve_user_path(selected_value)
    available_result_directories = discover_result_directories(result_root_paths)
    return _select_result_path(available_result_directories, None)


def _resolve_requested_compare_result_paths(
    selected_values: list[str],
    baseline_path: Path | None,
) -> list[Path]:
    selected_paths: list[Path] = []
    seen_paths: set[Path] = set()
    for selected_value in selected_values:
        if not selected_value:
            continue
        resolved = _resolve_user_path(selected_value)
        if baseline_path is not None and resolved == baseline_path:
            continue
        if resolved in seen_paths:
            continue
        selected_paths.append(resolved)
        seen_paths.add(resolved)
    return selected_paths


def _extract_solver_names(summary_frame: pd.DataFrame, status_frame: pd.DataFrame) -> list[str]:
    if not summary_frame.empty:
        return summary_frame["solver"].astype(str).tolist()
    reserved_columns = {
        "id",
        "puzzle_type",
        "answer",
        "prompt",
        "num_solvers_correct",
        "num_applicable_solvers",
        "solved_by_any",
        "baseline_status",
        "target_status",
        "compare_status",
    }
    return [column for column in status_frame.columns if column not in reserved_columns]


def _select_problem_id(status_frame: pd.DataFrame, selected_problem_id: str | None) -> str | None:
    if status_frame.empty:
        return None
    available_ids = set(status_frame["id"].astype(str))
    if selected_problem_id and selected_problem_id in available_ids:
        return selected_problem_id
    return str(status_frame.iloc[0]["id"])


def _select_corpus_id(corpus_frame: pd.DataFrame, selected_corpus_id: str | None) -> str | None:
    if corpus_frame.empty:
        return None
    available_ids = set(corpus_frame["corpus_id"].astype(str))
    if selected_corpus_id and selected_corpus_id in available_ids:
        return selected_corpus_id
    return str(corpus_frame.iloc[0]["corpus_id"])


def _select_trace_id(trace_entries: list[dict[str, object]], selected_trace_id: str | None) -> str | None:
    if not trace_entries:
        return None
    available_ids = {str(entry["trace_id"]) for entry in trace_entries}
    if selected_trace_id and selected_trace_id in available_ids:
        return selected_trace_id
    return str(trace_entries[-1]["trace_id"])


def _select_diff_trace_id(
    trace_entries: list[dict[str, object]],
    selected_trace_id: str | None,
    selected_diff_trace_id: str | None,
) -> str | None:
    if not trace_entries or selected_trace_id is None:
        return None
    available_ids = {str(entry["trace_id"]) for entry in trace_entries}
    if (
        selected_diff_trace_id
        and selected_diff_trace_id in available_ids
        and selected_diff_trace_id != selected_trace_id
    ):
        return selected_diff_trace_id
    return None


def _filter_status_frame(status_frame: pd.DataFrame, query: str, status_filter: str) -> pd.DataFrame:
    filtered = status_frame.copy()
    if "compare_status" in filtered.columns:
        if status_filter != "all":
            filtered = filtered.loc[filtered["compare_status"] == status_filter]
    else:
        if status_filter == "solved":
            filtered = filtered.loc[filtered["solved_by_any"]]
        elif status_filter == "unsolved":
            filtered = filtered.loc[~filtered["solved_by_any"]]

    query_text = query.strip().lower()
    if not query_text:
        return filtered.reset_index(drop=True)

    searchable = (
        filtered["id"].astype(str).str.lower()
        + " "
        + filtered["puzzle_type"].astype(str).str.lower()
        + " "
        + filtered.get("puzzle_subtype", pd.Series("", index=filtered.index)).astype(str).str.lower()
        + " "
        + filtered["answer"].fillna("").astype(str).str.lower()
        + " "
        + filtered["prompt"].fillna("").astype(str).str.lower()
    )
    return filtered.loc[searchable.str.contains(query_text, na=False)].reset_index(drop=True)


def _build_problem_rows(
    filtered_status_frame: pd.DataFrame,
    selected_problem_id: str | None,
) -> list[dict[str, object]]:
    page_frame = filtered_status_frame.copy()
    rows: list[dict[str, object]] = []
    for record in page_frame.to_dict(orient="records"):
        if record.get("compare_status"):
            record["problem_status"] = str(record["compare_status"])
        else:
            record["problem_status"] = _derive_problem_status(record, int(record.get("num_applicable_solvers", 0) or 0))
        record["problem_status_label"] = _format_problem_status_label(record["problem_status"])
        record["puzzle_label"] = _puzzle_meta(str(record["puzzle_type"]))["label"]
        record["badge_class"] = _puzzle_meta(str(record["puzzle_type"]))["badge_class"]
        record["puzzle_subtype"] = str(record.get("puzzle_subtype", "") or "")
        record["puzzle_subtype_label"] = _puzzle_subtype_meta(
            str(record["puzzle_type"]),
            record["puzzle_subtype"],
        )["label"]
        record["puzzle_subtype_badge_class"] = _puzzle_subtype_meta(
            str(record["puzzle_type"]),
            record["puzzle_subtype"],
        )["badge_class"]
        record["puzzle_display_label"] = _format_puzzle_display_label(
            str(record["puzzle_type"]),
            record["puzzle_subtype"],
        )
        record["selected"] = selected_problem_id is not None and str(record["id"]) == selected_problem_id
        rows.append(record)
    return rows


def _build_analyze_rows(
    filtered_status_frame: pd.DataFrame,
    result_frame: pd.DataFrame,
    solver_names: list[str],
    analyze_focus: str,
) -> list[dict[str, object]]:
    representative_results: dict[str, dict[str, object]] = {}
    if not result_frame.empty:
        representative_frame = result_frame.drop_duplicates(subset=["id"], keep="last")
        representative_results = {
            str(record["id"]): record
            for record in representative_frame.to_dict(orient="records")
        }
    solver_status_column = next((solver_name for solver_name in solver_names if solver_name in filtered_status_frame.columns), None)

    rows: list[dict[str, object]] = []
    for status_record in filtered_status_frame.to_dict(orient="records"):
        problem_id = str(status_record["id"])
        prompt = str(status_record.get("prompt", "") or "")
        result_record = representative_results.get(problem_id)
        result_status = _result_record_status(result_record)
        if solver_status_column is not None:
            status_value = status_record.get(solver_status_column)
            if status_value is not None and not pd.isna(status_value):
                result_status = str(status_value)
        logprob_trace = _load_logprob_trace(result_record)
        worst_tokens = logprob_trace["worst_tokens"] if logprob_trace is not None else []
        worst_token = worst_tokens[0] if worst_tokens else None
        completion_min_logprob = _coerce_float(result_record.get("completion_min_logprob")) if result_record else None
        worst_token_text = str(worst_token.get("text", "")) if worst_token is not None else "-"
        if not worst_token_text:
            worst_token_text = "-"
        prediction = _none_if_na(result_record.get("prediction")) if result_record is not None else None
        raw_output = _none_if_na(result_record.get("raw_output")) if result_record is not None else None
        completion_token_count = _coerce_int(result_record.get("completion_token_count")) if result_record else None
        rows.append(
            {
                "id": problem_id,
                "prompt": prompt,
                "output_text_for_token_count": raw_output or prediction or "",
                "output_token_count": completion_token_count,
                "puzzle_type": str(status_record["puzzle_type"]),
                "puzzle_subtype": str(status_record.get("puzzle_subtype", "") or ""),
                "puzzle_label": _puzzle_meta(str(status_record["puzzle_type"]))["label"],
                "badge_class": _puzzle_meta(str(status_record["puzzle_type"]))["badge_class"],
                "puzzle_subtype_label": _puzzle_subtype_meta(
                    str(status_record["puzzle_type"]),
                    str(status_record.get("puzzle_subtype", "") or ""),
                )["label"],
                "puzzle_subtype_badge_class": _puzzle_subtype_meta(
                    str(status_record["puzzle_type"]),
                    str(status_record.get("puzzle_subtype", "") or ""),
                )["badge_class"],
                "puzzle_display_label": _format_puzzle_display_label(
                    str(status_record["puzzle_type"]),
                    str(status_record.get("puzzle_subtype", "") or ""),
                ),
                "status": result_status,
                "status_label": _format_solver_status(result_status),
                "is_correct": result_status == "correct",
                "answer": str(status_record.get("answer", "") or ""),
                "ground_truth": str(status_record.get("answer", "") or ""),
                "prediction": prediction,
                "completion_min_logprob": completion_min_logprob,
                "completion_min_logprob_label": _format_logprob_number(completion_min_logprob),
                "worst_token_text": worst_token_text,
                "worst_token_logprob": _coerce_float(worst_token.get("logprob")) if worst_token is not None else None,
                "worst_token_logprob_label": _format_logprob_number(
                    _coerce_float(worst_token.get("logprob")) if worst_token is not None else None
                ),
            }
        )

    rows = _filter_analyze_rows(rows, analyze_focus)
    rows = _sort_analyze_rows(rows, descending=analyze_focus == "best")
    return rows


def _filter_corpus_frame(corpus_frame: pd.DataFrame, query: str) -> pd.DataFrame:
    if corpus_frame.empty:
        return corpus_frame
    query_text = query.strip().lower()
    if not query_text:
        return corpus_frame.reset_index(drop=True)

    searchable = (
        corpus_frame["dataset_name"].astype(str).str.lower()
        + " "
        + corpus_frame["problem_type"].astype(str).str.lower()
        + " "
        + corpus_frame.get("problem_subtype", pd.Series("", index=corpus_frame.index)).astype(str).str.lower()
        + " "
        + corpus_frame["source_id"].fillna("").astype(str).str.lower()
        + " "
        + corpus_frame["answer"].fillna("").astype(str).str.lower()
        + " "
        + corpus_frame["template"].fillna("").astype(str).str.lower()
    )
    return corpus_frame.loc[searchable.str.contains(query_text, na=False)].reset_index(drop=True)


def _build_corpus_rows(
    *,
    corpus_page_frame: pd.DataFrame,
    selected_corpus_id: str | None,
    data_root: str,
    requested_problem_path: Path | None,
    result_roots: str,
    selected_result_directory: Path | None,
    query: str,
    current_page: int,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for record in corpus_page_frame.to_dict(orient="records"):
        corpus_row = dict(record)
        corpus_row["selected"] = selected_corpus_id is not None and str(record["corpus_id"]) == selected_corpus_id
        corpus_row["output_text_for_token_count"] = _build_corpus_output_token_text(record)
        corpus_row["output_token_count"] = None
        puzzle_type = str(record["problem_type"])
        puzzle_subtype = str(record.get("problem_subtype", "") or "")
        corpus_row["puzzle_label"] = _puzzle_meta(puzzle_type)["label"]
        corpus_row["puzzle_subtype"] = puzzle_subtype
        corpus_row["puzzle_subtype_label"] = _puzzle_subtype_meta(puzzle_type, puzzle_subtype)["label"]
        corpus_row["puzzle_subtype_badge_class"] = _puzzle_subtype_meta(puzzle_type, puzzle_subtype)["badge_class"]
        corpus_row["puzzle_display_label"] = _format_puzzle_display_label(puzzle_type, puzzle_subtype)
        corpus_row["href"] = _build_corpus_view_link(
            corpus_id=str(record["corpus_id"]),
            data_root=data_root,
            selected_problem_path=requested_problem_path,
            result_roots=result_roots,
            selected_result_directory=selected_result_directory,
            query=query,
            current_page=current_page,
        )
        rows.append(corpus_row)
    return rows


def _build_corpus_detail(corpus_frame: pd.DataFrame, corpus_id: str | None) -> dict[str, object] | None:
    if corpus_id is None or corpus_frame.empty:
        return None
    selected = corpus_frame.loc[corpus_frame["corpus_id"] == corpus_id]
    if selected.empty:
        return None
    record = selected.iloc[0].to_dict()
    puzzle_type = str(record["problem_type"])
    puzzle_subtype = str(record.get("problem_subtype", "") or "")
    return {
        "corpus_id": str(record["corpus_id"]),
        "dataset_name": str(record["dataset_name"]),
        "source_id": _none_if_na(record.get("source_id")),
        "sample_id": _none_if_na(record.get("sample_id")),
        "puzzle_type": puzzle_type,
        "puzzle_subtype": puzzle_subtype,
        "puzzle_label": _puzzle_meta(puzzle_type)["label"],
        "badge_class": _puzzle_meta(puzzle_type)["badge_class"],
        "puzzle_subtype_label": _puzzle_subtype_meta(puzzle_type, puzzle_subtype)["label"],
        "puzzle_subtype_badge_class": _puzzle_subtype_meta(puzzle_type, puzzle_subtype)["badge_class"],
        "puzzle_display_label": _format_puzzle_display_label(puzzle_type, puzzle_subtype),
        "prompt": _none_if_na(record.get("prompt")) or "",
        "answer": _none_if_na(record.get("answer")),
        "template": _none_if_na(record.get("template")),
        "assistant_reasoning": _none_if_na(record.get("assistant_reasoning")),
        "assistant_answer": _none_if_na(record.get("assistant_answer")),
    }


def _load_trace_entries(trace_directory: Path) -> list[dict[str, object]]:
    """`docs/trace` 配下の Markdown trace を読み込む。"""

    if not trace_directory.exists() or not trace_directory.is_dir():
        return []

    trace_entries: list[dict[str, object]] = []
    for trace_path in sorted(trace_directory.glob("*.md")):
        parsed = _parse_trace_markdown(trace_path)
        metadata = parsed["metadata"]
        trace_id = str(metadata.get("trace_id") or trace_path.stem)
        trace_entries.append(
            {
                "trace_id": trace_id,
                "sample_id": str(metadata.get("sample_id") or ""),
                "problem_type": str(metadata.get("problem_type") or ""),
                "status": str(metadata.get("status") or ""),
                "variant_label": str(metadata.get("variant_label") or ""),
                "title": parsed["title"] or str(metadata.get("variant_label") or trace_id),
                "path": trace_path,
                "path_label": _display_path(trace_path),
                "prompt_text": parsed["prompt_text"],
                "trace_text": parsed["trace_text"],
                "preview": _build_trace_preview(parsed["trace_text"] or parsed["prompt_text"]),
            }
        )
    return trace_entries


def _parse_trace_markdown(trace_path: Path) -> dict[str, object]:
    """front matter と本文を分離して返す。"""

    raw_text = trace_path.read_text(encoding="utf-8")
    metadata: dict[str, object] = {}
    body_text = raw_text

    if raw_text.startswith("---\n"):
        delimiter = "\n---\n"
        delimiter_index = raw_text.find(delimiter, 4)
        if delimiter_index >= 0:
            front_matter_text = raw_text[4:delimiter_index]
            body_text = raw_text[delimiter_index + len(delimiter) :]
            loaded = yaml.safe_load(front_matter_text)
            if isinstance(loaded, dict):
                metadata = loaded

    title = ""
    for line in body_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("# "):
            title = stripped.removeprefix("# ").strip()
            break

    prompt_text = _extract_markdown_section(body_text, "Prompt")
    trace_text = _extract_markdown_section(body_text, "Trace")

    return {
        "metadata": metadata,
        "title": title,
        "prompt_text": prompt_text,
        "trace_text": trace_text,
    }


def _extract_markdown_section(body_text: str, heading: str) -> str:
    lines = body_text.splitlines()
    section_start: int | None = None
    collected_lines: list[str] = []
    for index, line in enumerate(lines):
        if line.strip() == f"## {heading}":
            section_start = index + 1
            break
    if section_start is None:
        return ""

    for line in lines[section_start:]:
        if line.startswith("## "):
            break
        collected_lines.append(line)
    return _normalize_trace_section_text(collected_lines)


def _normalize_trace_section_text(lines: list[str]) -> str:
    trimmed_lines = list(lines)
    while trimmed_lines and not trimmed_lines[0].strip():
        trimmed_lines.pop(0)
    while trimmed_lines and not trimmed_lines[-1].strip():
        trimmed_lines.pop()
    if len(trimmed_lines) >= 2 and trimmed_lines[0].startswith("```") and trimmed_lines[-1].startswith("```"):
        trimmed_lines = trimmed_lines[1:-1]
    return "\n".join(trimmed_lines).strip()


def _build_trace_preview(body_text: str, max_length: int = 160) -> str:
    preview_source = " ".join(line.strip() for line in body_text.splitlines() if line.strip())
    if len(preview_source) <= max_length:
        return preview_source
    return preview_source[: max_length - 1].rstrip() + "…"


def _find_trace_entry(trace_entries: list[dict[str, object]], trace_id: str | None) -> dict[str, object] | None:
    if trace_id is None:
        return None
    for entry in trace_entries:
        if str(entry["trace_id"]) == trace_id:
            return entry
    return None


def _build_trace_rows(
    *,
    trace_entries: list[dict[str, object]],
    selected_trace_id: str | None,
    selected_diff_trace_id: str | None,
    data_root: str,
    requested_problem_path: Path | None,
    result_roots: str,
    selected_result_directory: Path | None,
    selected_compare_directories: list[Path],
    selected_focus_directory: Path | None,
    query: str,
    status_filter: str,
    analyze_focus: str,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for entry in trace_entries:
        entry_trace_id = str(entry["trace_id"])
        rows.append(
            {
                "trace_id": entry_trace_id,
                "sample_id": str(entry["sample_id"]),
                "problem_type": str(entry["problem_type"]),
                "status": str(entry["status"]),
                "variant_label": str(entry["variant_label"] or entry["title"]),
                "title": str(entry["title"]),
                "path_label": str(entry["path_label"]),
                "preview": str(entry["preview"]),
                "selected": selected_trace_id == entry_trace_id,
                "diff_selected": selected_diff_trace_id == entry_trace_id,
                "primary_href": _build_detail_link(
                    problem_id=None,
                    data_root=data_root,
                    selected_problem_path=requested_problem_path,
                    result_roots=result_roots,
                    selected_result_directory=selected_result_directory,
                    selected_compare_directories=selected_compare_directories,
                    selected_focus_directory=selected_focus_directory,
                    query=query,
                    status_filter=status_filter,
                    view_mode="trace",
                    analyze_focus=analyze_focus,
                    current_page=1,
                    corpus_id=None,
                    trace_id=entry_trace_id,
                    diff_trace_id=selected_diff_trace_id if selected_diff_trace_id != entry_trace_id else None,
                ),
                "diff_href": None
                if selected_trace_id is None or entry_trace_id == selected_trace_id
                else _build_detail_link(
                    problem_id=None,
                    data_root=data_root,
                    selected_problem_path=requested_problem_path,
                    result_roots=result_roots,
                    selected_result_directory=selected_result_directory,
                    selected_compare_directories=selected_compare_directories,
                    selected_focus_directory=selected_focus_directory,
                    query=query,
                    status_filter=status_filter,
                    view_mode="trace",
                    analyze_focus=analyze_focus,
                    current_page=1,
                    corpus_id=None,
                    trace_id=selected_trace_id,
                    diff_trace_id=entry_trace_id,
                ),
            }
        )
    return rows


def _build_trace_detail(
    trace_entries: list[dict[str, object]],
    selected_trace_id: str | None,
) -> dict[str, object] | None:
    selected_entry = _find_trace_entry(trace_entries, selected_trace_id)
    if selected_entry is None:
        return None
    return {
        "trace_id": str(selected_entry["trace_id"]),
        "prompt_text": str(selected_entry["prompt_text"]),
        "trace_text": str(selected_entry["trace_text"]),
    }


def _build_trace_diff(
    trace_entries: list[dict[str, object]],
    selected_trace_id: str | None,
    selected_diff_trace_id: str | None,
) -> dict[str, object] | None:
    current_entry = _find_trace_entry(trace_entries, selected_trace_id)
    base_entry = _find_trace_entry(trace_entries, selected_diff_trace_id)
    if current_entry is None or base_entry is None:
        return None

    left_lines = str(base_entry["trace_text"]).splitlines()
    right_lines = str(current_entry["trace_text"]).splitlines()
    context_line_count = max(len(left_lines), len(right_lines), 1)
    diff_lines = list(
        difflib.unified_diff(
            left_lines,
            right_lines,
            fromfile=str(base_entry["trace_id"]),
            tofile=str(current_entry["trace_id"]),
            n=context_line_count,
            lineterm="",
        )
    )
    return {
        "left_trace_id": str(base_entry["trace_id"]),
        "right_trace_id": str(current_entry["trace_id"]),
        "prompt_text": str(current_entry["prompt_text"]),
        "lines": [
            {"text": line, "kind": _trace_diff_line_kind(line)}
            for line in diff_lines
            if not line.startswith(("--- ", "+++ ", "@@"))
        ],
    }


def _trace_diff_line_kind(line: str) -> str:
    if line.startswith(("--- ", "+++ ", "@@")):
        return "header"
    if line.startswith("+"):
        return "add"
    if line.startswith("-"):
        return "remove"
    return "context"


def _mark_selected_rows(
    *,
    rows: list[dict[str, object]],
    selected_id: str | None,
    id_key: str,
) -> list[dict[str, object]]:
    marked_rows: list[dict[str, object]] = []
    for row in rows:
        marked_row = dict(row)
        marked_row["selected"] = selected_id is not None and str(marked_row.get(id_key)) == selected_id
        marked_rows.append(marked_row)
    return marked_rows


def _filter_analyze_rows(rows: list[dict[str, object]], analyze_focus: str) -> list[dict[str, object]]:
    if analyze_focus == "correct":
        return [row for row in rows if row["status"] == "correct"]
    if analyze_focus == "incorrect":
        return [row for row in rows if row["status"] != "correct"]
    return rows


def _sort_analyze_rows(rows: list[dict[str, object]], *, descending: bool) -> list[dict[str, object]]:
    scored_rows = [row for row in rows if row["completion_min_logprob"] is not None]
    missing_rows = [row for row in rows if row["completion_min_logprob"] is None]
    sorted_rows = sorted(
        scored_rows,
        key=lambda row: (
            float(row["completion_min_logprob"]),
            str(row["id"]),
        ),
        reverse=descending,
    )
    return sorted_rows + missing_rows


def _build_problem_link_state(
    data_root: str,
    requested_problem_path: Path | None,
    result_roots: str,
    selected_result_directory: Path | None,
    selected_compare_directories: list[Path],
    selected_focus_directory: Path | None,
    query: str,
    status_filter: str,
    view_mode: str,
    analyze_focus: str,
    current_page: int,
) -> dict[str, object]:
    return {
        "view_path": "",
        "detail_path": "problem-detail",
        "query_params": _build_detail_query_params(
            problem_id=None,
            data_root=data_root,
            selected_problem_path=requested_problem_path,
            result_roots=result_roots,
            selected_result_directory=selected_result_directory,
            selected_compare_directories=selected_compare_directories,
            selected_focus_directory=selected_focus_directory,
            query=query,
            status_filter=status_filter,
            view_mode=view_mode,
            analyze_focus=analyze_focus,
            current_page=current_page,
            corpus_id=None,
            trace_id=None,
            diff_trace_id=None,
        ),
    }


def _workspace_for_view_mode(view_mode: str) -> str:
    if view_mode in {"trace", "tokenizer"}:
        return view_mode
    return "evaluation"


def _build_workspace_links(
    selected_problem_id: str | None,
    data_root: str,
    requested_problem_path: Path | None,
    result_roots: str,
    selected_result_directory: Path | None,
    selected_compare_directories: list[Path],
    selected_focus_directory: Path | None,
    query: str,
    status_filter: str,
    view_mode: str,
    analyze_focus: str,
    trace_id: str | None,
    diff_trace_id: str | None,
) -> list[dict[str, object]]:
    evaluation_href = _build_detail_link(
        problem_id=selected_problem_id or None,
        data_root=data_root,
        selected_problem_path=requested_problem_path,
        result_roots=result_roots,
        selected_result_directory=selected_result_directory,
        selected_compare_directories=selected_compare_directories,
        selected_focus_directory=selected_focus_directory,
        query=query,
        status_filter=status_filter,
        view_mode="grid",
        analyze_focus=analyze_focus,
        current_page=1,
        corpus_id=None,
        trace_id=None,
        diff_trace_id=None,
    )
    tokenizer_href = _build_detail_link(
        problem_id=None,
        data_root=data_root,
        selected_problem_path=requested_problem_path,
        result_roots=result_roots,
        selected_result_directory=selected_result_directory,
        selected_compare_directories=selected_compare_directories,
        selected_focus_directory=selected_focus_directory,
        query=query,
        status_filter=status_filter,
        view_mode="tokenizer",
        analyze_focus=analyze_focus,
        current_page=1,
        corpus_id=None,
        trace_id=None,
        diff_trace_id=None,
    )
    trace_href = _build_detail_link(
        problem_id=None,
        data_root=data_root,
        selected_problem_path=requested_problem_path,
        result_roots=result_roots,
        selected_result_directory=selected_result_directory,
        selected_compare_directories=selected_compare_directories,
        selected_focus_directory=selected_focus_directory,
        query=query,
        status_filter=status_filter,
        view_mode="trace",
        analyze_focus=analyze_focus,
        current_page=1,
        corpus_id=None,
        trace_id=trace_id,
        diff_trace_id=diff_trace_id,
    )
    active_workspace = _workspace_for_view_mode(view_mode)
    return [
        {
            "label": "Evaluation Runs",
            "href": evaluation_href,
            "active": active_workspace == "evaluation",
            "disabled": False,
            "workspace": "evaluation",
        },
        {
            "label": "Trace Library",
            "href": trace_href,
            "active": active_workspace == "trace",
            "disabled": False,
            "workspace": "trace",
        },
        {
            "label": "Tokenizer",
            "href": tokenizer_href,
            "active": active_workspace == "tokenizer",
            "disabled": False,
            "workspace": "tokenizer",
        },
    ]


def _build_evaluation_view_links(
    selected_problem_id: str | None,
    data_root: str,
    requested_problem_path: Path | None,
    result_roots: str,
    selected_result_directory: Path | None,
    selected_compare_directories: list[Path],
    selected_focus_directory: Path | None,
    query: str,
    status_filter: str,
    view_mode: str,
    analyze_focus: str,
    compare_mode: bool,
    corpus_enabled: bool,
    corpus_id: str | None,
) -> list[dict[str, object]]:
    grid_href = _build_detail_link(
        problem_id=selected_problem_id or None,
        data_root=data_root,
        selected_problem_path=requested_problem_path,
        result_roots=result_roots,
        selected_result_directory=selected_result_directory,
        selected_compare_directories=selected_compare_directories,
        selected_focus_directory=selected_focus_directory,
        query=query,
        status_filter=status_filter,
        view_mode="grid",
        analyze_focus=analyze_focus,
        current_page=1,
        corpus_id=None,
        trace_id=None,
        diff_trace_id=None,
    )
    analyze_href = _build_detail_link(
        problem_id=selected_problem_id or None,
        data_root=data_root,
        selected_problem_path=requested_problem_path,
        result_roots=result_roots,
        selected_result_directory=selected_result_directory,
        selected_compare_directories=selected_compare_directories,
        selected_focus_directory=selected_focus_directory,
        query=query,
        status_filter=status_filter,
        view_mode="analyze",
        analyze_focus=analyze_focus,
        current_page=1,
        corpus_id=None,
        trace_id=None,
        diff_trace_id=None,
    )
    corpus_href = _build_detail_link(
        problem_id=None,
        data_root=data_root,
        selected_problem_path=requested_problem_path,
        result_roots=result_roots,
        selected_result_directory=selected_result_directory,
        selected_compare_directories=selected_compare_directories,
        selected_focus_directory=selected_focus_directory,
        query=query,
        status_filter=status_filter,
        view_mode="corpus",
        analyze_focus=analyze_focus,
        current_page=1,
        corpus_id=corpus_id,
        trace_id=None,
        diff_trace_id=None,
    )
    return [
        {
            "label": "Grid",
            "href": grid_href,
            "active": view_mode == "grid",
            "disabled": False,
            "mode": "grid",
        },
        {
            "label": "Analyze",
            "href": analyze_href if not compare_mode else grid_href,
            "active": view_mode == "analyze" and not compare_mode,
            "disabled": compare_mode,
            "mode": "analyze",
        },
        {
            "label": "Corpus",
            "href": corpus_href if not compare_mode else grid_href,
            "active": view_mode == "corpus" and corpus_enabled and not compare_mode,
            "disabled": compare_mode or not corpus_enabled,
            "mode": "corpus",
        },
    ]


def _build_tokenizer_state() -> dict[str, object]:
    return {
        "model_name": DEFAULT_NEMOTRON_TOKENIZER,
        "context_limit": DEFAULT_CONTEXT_LIMIT,
        "tokenize_path": "tokenize",
    }


def _build_page_links(
    *,
    data_root: str,
    requested_problem_path: Path | None,
    result_roots: str,
    selected_result_directory: Path | None,
    selected_compare_directories: list[Path],
    selected_focus_directory: Path | None,
    query: str,
    status_filter: str,
    view_mode: str,
    analyze_focus: str,
    current_page: int,
    page_count: int,
    problem_id: str | None,
    corpus_id: str | None,
) -> list[dict[str, object]]:
    page_numbers = sorted({1, page_count, current_page - 1, current_page, current_page + 1})
    links: list[dict[str, object]] = [
        {
            "label": "Prev",
            "href": _build_detail_link(
                problem_id=problem_id,
                data_root=data_root,
                selected_problem_path=requested_problem_path,
                result_roots=result_roots,
                selected_result_directory=selected_result_directory,
                selected_compare_directories=selected_compare_directories,
                selected_focus_directory=selected_focus_directory,
                query=query,
                status_filter=status_filter,
                view_mode=view_mode,
                analyze_focus=analyze_focus,
                current_page=max(1, current_page - 1),
                corpus_id=corpus_id,
            ),
            "active": False,
            "disabled": current_page <= 1,
        }
    ]
    for page_number in page_numbers:
        if page_number < 1 or page_number > page_count:
            continue
        links.append(
            {
                "label": str(page_number),
                "href": _build_detail_link(
                    problem_id=problem_id,
                    data_root=data_root,
                    selected_problem_path=requested_problem_path,
                    result_roots=result_roots,
                    selected_result_directory=selected_result_directory,
                    selected_compare_directories=selected_compare_directories,
                    selected_focus_directory=selected_focus_directory,
                    query=query,
                    status_filter=status_filter,
                    view_mode=view_mode,
                    analyze_focus=analyze_focus,
                    current_page=page_number,
                    corpus_id=corpus_id,
                ),
                "active": page_number == current_page,
                "disabled": False,
            }
        )
    links.append(
        {
            "label": "Next",
            "href": _build_detail_link(
                problem_id=problem_id,
                data_root=data_root,
                selected_problem_path=requested_problem_path,
                result_roots=result_roots,
                selected_result_directory=selected_result_directory,
                selected_compare_directories=selected_compare_directories,
                selected_focus_directory=selected_focus_directory,
                query=query,
                status_filter=status_filter,
                view_mode=view_mode,
                analyze_focus=analyze_focus,
                current_page=min(page_count, current_page + 1),
                corpus_id=corpus_id,
            ),
            "active": False,
            "disabled": current_page >= page_count,
        }
    )
    return links


def _build_corpus_view_link(
    *,
    corpus_id: str,
    data_root: str,
    selected_problem_path: Path | None,
    result_roots: str,
    selected_result_directory: Path | None,
    query: str,
    current_page: int,
) -> str:
    return _build_detail_link(
        problem_id=None,
        data_root=data_root,
        selected_problem_path=selected_problem_path,
        result_roots=result_roots,
        selected_result_directory=selected_result_directory,
        selected_compare_directories=[],
        selected_focus_directory=None,
        query=query,
        status_filter="all",
        view_mode="corpus",
        analyze_focus="worst",
        current_page=current_page,
        corpus_id=corpus_id,
    )


def _build_overview_groups(problem_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped_rows: dict[str, list[dict[str, object]]] = {}
    for row in problem_rows:
        grouped_rows.setdefault(str(row["puzzle_type"]), []).append(row)

    groups: list[dict[str, object]] = []
    for puzzle_type in PUZZLE_ORDER:
        rows = grouped_rows.get(puzzle_type, [])
        if not rows:
            continue
        subgroups = _build_overview_subgroups(puzzle_type, rows)
        if any("compare_status" in row for row in rows):
            groups.append(
                {
                    "puzzle_type": puzzle_type,
                    "label": _puzzle_meta(puzzle_type)["label"],
                    "badge_class": _puzzle_meta(puzzle_type)["badge_class"],
                    "count": len(rows),
                    "compare_mode": True,
                    "num_both_correct": sum(1 for row in rows if row.get("problem_status") == "both_correct"),
                    "num_target_only_correct": sum(
                        1 for row in rows if row.get("problem_status") == "target_only_correct"
                    ),
                    "num_baseline_only_correct": sum(
                        1 for row in rows if row.get("problem_status") == "baseline_only_correct"
                    ),
                    "num_both_wrong": sum(1 for row in rows if row.get("problem_status") == "both_wrong"),
                    "accuracy_label": _format_optional_ratio(
                        sum(
                            1
                            for row in rows
                            if row.get("problem_status") in {"both_correct", "target_only_correct"}
                        )
                        / len(rows)
                        if rows
                        else None
                    ),
                    "subgroups": subgroups,
                    "problem_items": rows,
                }
            )
            continue

        num_solved = sum(1 for row in rows if bool(row.get("solved_by_any")))
        num_unsolved = len(rows) - num_solved
        groups.append(
            {
                "puzzle_type": puzzle_type,
                "label": _puzzle_meta(puzzle_type)["label"],
                "badge_class": _puzzle_meta(puzzle_type)["badge_class"],
                "count": len(rows),
                "compare_mode": False,
                "num_solved": num_solved,
                "num_unsolved": num_unsolved,
                "accuracy_label": _format_optional_ratio(num_solved / len(rows) if rows else None),
                "subgroups": subgroups,
                "problem_items": rows,
            }
        )
    return groups


def _build_overview_subgroups(puzzle_type: str, rows: list[dict[str, object]]) -> list[dict[str, object]]:
    if puzzle_type != "equation_transformation":
        return []

    grouped_rows: dict[str, list[dict[str, object]]] = {}
    for row in rows:
        grouped_rows.setdefault(str(row.get("puzzle_subtype", "") or ""), []).append(row)

    subgroups: list[dict[str, object]] = []
    for puzzle_subtype in EQUATION_TRANSFORMATION_SUBTYPE_ORDER:
        subtype_rows = grouped_rows.get(puzzle_subtype, [])
        if not subtype_rows:
            continue
        label = _puzzle_subtype_meta(puzzle_type, puzzle_subtype)["label"] or "Other"
        subgroup_record: dict[str, object] = {
            "puzzle_subtype": puzzle_subtype,
            "label": label,
            "count": len(subtype_rows),
            "problem_items": subtype_rows,
        }
        if any("compare_status" in row for row in subtype_rows):
            subgroup_record["compare_mode"] = True
            subgroup_record["num_both_correct"] = sum(
                1 for row in subtype_rows if row.get("problem_status") == "both_correct"
            )
            subgroup_record["num_target_only_correct"] = sum(
                1 for row in subtype_rows if row.get("problem_status") == "target_only_correct"
            )
            subgroup_record["num_baseline_only_correct"] = sum(
                1 for row in subtype_rows if row.get("problem_status") == "baseline_only_correct"
            )
            subgroup_record["num_both_wrong"] = sum(
                1 for row in subtype_rows if row.get("problem_status") == "both_wrong"
            )
            subgroup_record["accuracy_label"] = _format_optional_ratio(
                sum(
                    1
                    for row in subtype_rows
                    if row.get("problem_status") in {"both_correct", "target_only_correct"}
                )
                / len(subtype_rows)
                if subtype_rows
                else None
            )
        else:
            subgroup_record["compare_mode"] = False
            subgroup_record["num_solved"] = sum(1 for row in subtype_rows if bool(row.get("solved_by_any")))
            subgroup_record["num_unsolved"] = len(subtype_rows) - int(subgroup_record["num_solved"])
            subgroup_record["accuracy_label"] = _format_optional_ratio(
                int(subgroup_record["num_solved"]) / len(subtype_rows) if subtype_rows else None
            )
        subgroups.append(subgroup_record)
    return subgroups


def _build_problem_detail_lightweight(
    problem_frame: pd.DataFrame,
    baseline_result_frame: pd.DataFrame,
    selected_result_directory: Path | None,
    compare_directory_entries: list[dict[str, object]],
    selected_focus_directory: Path | None,
    problem_id: str | None,
) -> dict[str, object] | None:
    if problem_id is None or problem_frame.empty:
        return None

    selected_problem = problem_frame.loc[problem_frame["id"] == problem_id]
    if selected_problem.empty:
        return None
    problem_record = selected_problem.iloc[0].to_dict()

    if selected_result_directory is not None and compare_directory_entries and selected_focus_directory is not None:
        return _build_compare_mode_problem_detail(
            problem_frame=problem_frame,
            problem_record=problem_record,
            baseline_result_frame=baseline_result_frame,
            selected_result_directory=selected_result_directory,
            compare_directory_entries=compare_directory_entries,
            selected_focus_directory=selected_focus_directory,
            problem_id=problem_id,
        )

    return _build_single_mode_problem_detail(
        problem_record=problem_record,
        result_frame=baseline_result_frame,
        problem_id=problem_id,
    )


def _build_single_mode_problem_detail(
    problem_record: dict[str, object],
    result_frame: pd.DataFrame,
    problem_id: str,
) -> dict[str, object]:
    solver_names = result_frame["solver"].dropna().astype(str).drop_duplicates().tolist() if not result_frame.empty else []
    selected_results = result_frame.loc[result_frame["id"] == problem_id].drop_duplicates(subset=["solver"], keep="last")

    solver_details: list[dict[str, object]] = []
    num_solvers_correct = 0
    total_solvers = 0
    for solver_name in solver_names:
        matched_result = selected_results.loc[selected_results["solver"] == solver_name]
        detail_row = _build_solver_detail_row(
            solver_name=solver_name,
            result_record=matched_result.iloc[0].to_dict() if not matched_result.empty else None,
        )
        if detail_row["status"] == "correct":
            num_solvers_correct += 1
        if detail_row["status"] != "not_applicable":
            total_solvers += 1
        solver_details.append(detail_row)

    problem_status = _derive_problem_status(
        {
            "num_solvers_correct": num_solvers_correct,
            "num_applicable_solvers": total_solvers,
        },
        len(solver_names),
    )
    return _build_problem_detail_payload(
        problem_record=problem_record,
        num_solvers_correct=num_solvers_correct,
        total_solvers=total_solvers,
        problem_status=problem_status,
        mode="single",
        solver_details=solver_details,
    )


def _build_compare_mode_problem_detail(
    problem_frame: pd.DataFrame,
    problem_record: dict[str, object],
    baseline_result_frame: pd.DataFrame,
    selected_result_directory: Path,
    compare_directory_entries: list[dict[str, object]],
    selected_focus_directory: Path,
    problem_id: str,
) -> dict[str, object] | None:
    baseline_label = _display_path(selected_result_directory)
    focus_label = _display_path(selected_focus_directory)

    baseline_record = collapse_result_frame_to_problem(
        problem_frame=problem_frame,
        result_frame=baseline_result_frame,
        experiment_name=baseline_label,
        problem_id=problem_id,
    )
    focus_entry = next(
        (entry for entry in compare_directory_entries if entry["directory"] == selected_focus_directory),
        None,
    )
    if focus_entry is None:
        return None
    focus_record = collapse_result_frame_to_problem(
        problem_frame=problem_frame,
        result_frame=focus_entry["result_frame"],
        experiment_name=focus_label,
        problem_id=problem_id,
    )

    baseline_status = _result_record_status(baseline_record)
    focus_status = _result_record_status(focus_record)

    ordered_compare_entries = [focus_entry] + [
        entry for entry in compare_directory_entries if entry["directory"] != selected_focus_directory
    ]

    solver_details: list[dict[str, object]] = []
    detail_rows = [
        _build_solver_detail_row(solver_name=baseline_label, result_record=baseline_record),
    ]
    for entry in ordered_compare_entries:
        solver_name = _display_path(entry["directory"])
        collapsed_record = focus_record
        if entry["directory"] != selected_focus_directory:
            collapsed_record = collapse_result_frame_to_problem(
                problem_frame=problem_frame,
                result_frame=entry["result_frame"],
                experiment_name=solver_name,
                problem_id=problem_id,
            )
        detail_rows.append(_build_solver_detail_row(solver_name=solver_name, result_record=collapsed_record))

    num_solvers_correct = 0
    total_solvers = 0
    for detail_row in detail_rows:
        if detail_row["status"] == "correct":
            num_solvers_correct += 1
        if detail_row["status"] != "not_applicable":
            total_solvers += 1
        solver_details.append(detail_row)

    compare_status = _classify_compare_problem_status(baseline_status=baseline_status, target_status=focus_status)
    return _build_problem_detail_payload(
        problem_record=problem_record,
        num_solvers_correct=num_solvers_correct,
        total_solvers=total_solvers,
        problem_status=compare_status,
        mode="compare",
        solver_details=solver_details,
    )


def _build_problem_detail_payload(
    problem_record: dict[str, object],
    num_solvers_correct: int,
    total_solvers: int,
    problem_status: str,
    mode: str,
    solver_details: list[dict[str, object]],
) -> dict[str, object]:
    return {
        "id": str(problem_record["id"]),
        "prompt": str(problem_record["prompt"]),
        "answer": _none_if_na(problem_record.get("answer")),
        "puzzle_type": str(problem_record["puzzle_type"]),
        "puzzle_subtype": str(problem_record.get("puzzle_subtype", "") or ""),
        "puzzle_label": _puzzle_meta(str(problem_record["puzzle_type"]))["label"],
        "badge_class": _puzzle_meta(str(problem_record["puzzle_type"]))["badge_class"],
        "puzzle_subtype_label": _puzzle_subtype_meta(
            str(problem_record["puzzle_type"]),
            str(problem_record.get("puzzle_subtype", "") or ""),
        )["label"],
        "puzzle_subtype_badge_class": _puzzle_subtype_meta(
            str(problem_record["puzzle_type"]),
            str(problem_record.get("puzzle_subtype", "") or ""),
        )["badge_class"],
        "puzzle_display_label": _format_puzzle_display_label(
            str(problem_record["puzzle_type"]),
            str(problem_record.get("puzzle_subtype", "") or ""),
        ),
        "num_solvers_correct": num_solvers_correct,
        "solved_by_any": problem_status in {"solved", "partially_solved", "both_correct", "target_only_correct", "baseline_only_correct"},
        "problem_status": problem_status,
        "problem_status_label": _format_problem_status_label(problem_status),
        "total_solvers": total_solvers,
        "mode": mode,
        "solver_details": solver_details,
    }


def _build_solver_detail_row(
    solver_name: str,
    result_record: dict[str, object] | None,
    *,
    status_override: str | None = None,
) -> dict[str, object]:
    status = status_override or _result_record_status(result_record)
    return {
        "solver": solver_name,
        "status": status,
        "status_label": _format_solver_status(status),
        "prediction": _none_if_na(result_record.get("prediction")) if result_record is not None else None,
        "raw_output": _none_if_na(result_record.get("raw_output")) if result_record is not None else None,
        "logprob_trace": _load_logprob_trace(result_record),
        "source_path": _display_path(Path(str(result_record["source_path"])))
        if result_record is not None and result_record.get("source_path")
        else None,
    }


def _load_logprob_trace(result_record: dict[str, object] | None) -> dict[str, object] | None:  # noqa: C901
    """結果行に紐づく token logprob trace を読み込む。"""

    if result_record is None:
        return None
    raw_trace_path = _none_if_na(result_record.get("raw_trace_path"))
    source_path = _none_if_na(result_record.get("source_path"))
    if raw_trace_path is None or source_path is None:
        return None

    trace_path = Path(source_path).parent / raw_trace_path
    if not trace_path.exists():
        return None

    tokens: list[dict[str, object]] = []
    try:
        with trace_path.open(encoding="utf-8") as file:
            for line in file:
                stripped = line.strip()
                if not stripped:
                    continue
                payload = json.loads(stripped)
                if not isinstance(payload, dict):
                    continue
                segment = str(payload.get("segment", "completion"))
                logprob = _coerce_float(payload.get("logprob"))
                token = {
                    "token_index": _coerce_int(payload.get("token_index")),
                    "segment": segment,
                    "token_id": _coerce_int(payload.get("token_id")),
                    "text": str(payload.get("text", "")),
                    "logprob": logprob,
                    "logprob_label": _format_logprob_number(logprob),
                }
                tokens.append(token)
    except Exception:
        return None

    if not tokens:
        return None

    completion_tokens = [token for token in tokens if token["segment"] == "completion"]
    if not completion_tokens:
        return None

    completion_logprobs = [
        float(token["logprob"])
        for token in completion_tokens
        if token["logprob"] is not None
    ]
    logprob_min = min(completion_logprobs) if completion_logprobs else None
    logprob_max = max(completion_logprobs) if completion_logprobs else None
    for token in completion_tokens:
        severity = _normalize_logprob_severity(
            logprob=_coerce_float(token["logprob"]),
            logprob_min=logprob_min,
            logprob_max=logprob_max,
        )
        token["style"] = _build_logprob_token_style(
            segment=str(token["segment"]),
            logprob=_coerce_float(token["logprob"]),
            severity=severity,
        )

    scored_completion_tokens = [token for token in completion_tokens if token["logprob"] is not None]
    completion_token_count = _coerce_int(result_record.get("completion_token_count")) or len(
        completion_tokens
    )
    completion_avg_logprob = _coerce_float(result_record.get("completion_avg_logprob"))
    if completion_avg_logprob is None and scored_completion_tokens:
        completion_avg_logprob = sum(float(token["logprob"]) for token in scored_completion_tokens) / len(
            scored_completion_tokens
        )
    completion_min_logprob = _coerce_float(result_record.get("completion_min_logprob"))
    if completion_min_logprob is None and scored_completion_tokens:
        completion_min_logprob = min(float(token["logprob"]) for token in scored_completion_tokens)

    worst_tokens = sorted(scored_completion_tokens, key=lambda token: float(token["logprob"]))[:8]
    return {
        "trace_path": _display_path(trace_path),
        "tokens": completion_tokens,
        "worst_tokens": worst_tokens,
        "completion_token_count": completion_token_count,
        "completion_avg_logprob_label": _format_logprob_number(completion_avg_logprob),
        "completion_min_logprob_label": _format_logprob_number(completion_min_logprob),
    }


def _coerce_int(value: object) -> int | None:
    if value is None or pd.isna(value):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _coerce_float(value: object) -> float | None:
    if value is None or pd.isna(value):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _format_logprob_number(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value:.4f}"


def _add_output_token_count_labels(
    *,
    rows: list[dict[str, object]],
    token_count_cache: ViewerTokenCountCache,
) -> list[dict[str, object]]:
    for row in rows:
        token_count = _coerce_int(row.get("output_token_count"))
        if token_count is None:
            output_text = _none_if_na(row.get("output_text_for_token_count")) or ""
            token_count = token_count_cache.get_count(output_text) if output_text else None
        row["output_token_count"] = token_count
        row["output_token_count_label"] = _format_token_count_label(token_count)
    token_count_cache.save()
    return rows


def _sum_corpus_output_token_counts(
    corpus_frame: pd.DataFrame,
    token_count_cache: ViewerTokenCountCache,
) -> int | None:
    token_counts = []
    for record in corpus_frame.to_dict(orient="records"):
        output_text = _build_corpus_output_token_text(record)
        token_counts.append(token_count_cache.get_count(output_text) if output_text else None)
    present_counts = [token_count for token_count in token_counts if token_count is not None]
    if not present_counts or len(present_counts) != len(corpus_frame):
        return None
    return sum(present_counts)


def _format_token_count_label(value: int | None) -> str:
    if value is None:
        return "-"
    return f"{value:,}"


def _build_corpus_output_token_text(record: dict[str, object]) -> str:
    parts = [
        text
        for text in (
            _none_if_na(record.get("assistant_reasoning")),
            _none_if_na(record.get("assistant_answer")),
        )
        if text is not None
    ]
    if parts:
        return "\n".join(parts)
    return _none_if_na(record.get("answer")) or ""


def _build_token_cache_key(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _normalize_logprob_severity(
    *,
    logprob: float | None,
    logprob_min: float | None,
    logprob_max: float | None,
) -> float:
    if logprob is None or logprob_min is None or logprob_max is None:
        return 0.0
    if logprob_max <= logprob_min:
        return 0.5
    severity = (logprob_max - logprob) / (logprob_max - logprob_min)
    return max(0.0, min(severity, 1.0))


def _build_logprob_token_style(*, segment: str, logprob: float | None, severity: float) -> str:
    if segment != "completion" or logprob is None:
        return (
            "--logprob-strength: 0.000; "
            "--logprob-bg: rgba(226, 232, 240, 0.55); "
            "--logprob-text: #475569; "
            "--logprob-outline: none; "
            "--logprob-bg-dark: rgba(71, 85, 105, 0.44); "
            "--logprob-text-dark: #cbd5e1; "
            "--logprob-outline-dark: none;"
        )
    if severity <= 0.0:
        return (
            "--logprob-strength: 0.000; "
            "--logprob-bg: transparent; "
            "--logprob-text: #111827; "
            "--logprob-outline: none; "
            "--logprob-bg-dark: transparent; "
            "--logprob-text-dark: #e5e7eb; "
            "--logprob-outline-dark: none;"
        )
    background_lightness = 97.0 - (severity * 34.0)
    outline_alpha = 0.08 + (severity * 0.28)
    text_lightness = 23.0 - (severity * 6.0)
    dark_alpha = 0.18 + (severity * 0.42)
    dark_outline_alpha = 0.18 + (severity * 0.34)
    return (
        f"--logprob-strength: {severity:.3f}; "
        f"--logprob-bg: hsl(47 100% {background_lightness:.1f}%); "
        f"--logprob-text: hsl(28 70% {text_lightness:.1f}%); "
        f"--logprob-outline: inset 0 0 0 1px rgba(120, 53, 15, {outline_alpha:.3f}); "
        f"--logprob-bg-dark: rgba(245, 158, 11, {dark_alpha:.3f}); "
        "--logprob-text-dark: #fff7ed; "
        f"--logprob-outline-dark: inset 0 0 0 1px rgba(251, 191, 36, {dark_outline_alpha:.3f});"
    )


def _result_record_status(result_record: dict[str, object] | None) -> str:
    if result_record is None:
        return "missing"
    if not _coerce_bool(result_record.get("is_applicable"), default=True):
        return "not_applicable"
    if _none_if_na(result_record.get("prediction")) is None:
        return "missing"
    if _coerce_bool(result_record.get("is_correct"), default=False):
        return "correct"
    return "incorrect"


def _coerce_bool(value: object, *, default: bool) -> bool:
    if value is None or pd.isna(value):
        return default
    return bool(value)


def _classify_compare_problem_status(*, baseline_status: str, target_status: str) -> str:
    baseline_correct = baseline_status == "correct"
    target_correct = target_status == "correct"
    if baseline_correct and target_correct:
        return "both_correct"
    if baseline_correct:
        return "baseline_only_correct"
    if target_correct:
        return "target_only_correct"
    return "both_wrong"


def _build_problem_detail(
    problem_frame: pd.DataFrame,
    status_frame: pd.DataFrame,
    result_frame: pd.DataFrame,
    solver_names: list[str],
    problem_id: str | None,
) -> dict[str, object] | None:
    if problem_id is None or problem_frame.empty:
        return None

    selected_problem = problem_frame.loc[problem_frame["id"] == problem_id]
    if selected_problem.empty:
        return None
    problem_record = selected_problem.iloc[0].to_dict()

    status_record: dict[str, object] = {}
    matched_status = status_frame.loc[status_frame["id"] == problem_id]
    if not matched_status.empty:
        status_record = matched_status.iloc[0].to_dict()

    selected_results = result_frame.loc[result_frame["id"] == problem_id].drop_duplicates(subset=["solver"], keep="last")
    solver_details: list[dict[str, object]] = []
    for solver_name in solver_names:
        matched_result = selected_results.loc[selected_results["solver"] == solver_name]
        if matched_result.empty:
            solver_details.append(
                _build_solver_detail_row(
                    solver_name=solver_name,
                    result_record=None,
                    status_override=str(status_record.get(solver_name, "missing")),
                )
            )
            continue

        result_record = matched_result.iloc[0].to_dict()
        solver_details.append(
            _build_solver_detail_row(
                solver_name=solver_name,
                result_record=result_record,
                status_override=str(status_record.get(solver_name, "missing")),
            )
        )

    return {
        "id": str(problem_record["id"]),
        "prompt": str(problem_record["prompt"]),
        "answer": _none_if_na(problem_record.get("answer")),
        "puzzle_type": str(problem_record["puzzle_type"]),
        "puzzle_subtype": str(problem_record.get("puzzle_subtype", "") or ""),
        "puzzle_label": _puzzle_meta(str(problem_record["puzzle_type"]))["label"],
        "badge_class": _puzzle_meta(str(problem_record["puzzle_type"]))["badge_class"],
        "puzzle_subtype_label": _puzzle_subtype_meta(
            str(problem_record["puzzle_type"]),
            str(problem_record.get("puzzle_subtype", "") or ""),
        )["label"],
        "puzzle_subtype_badge_class": _puzzle_subtype_meta(
            str(problem_record["puzzle_type"]),
            str(problem_record.get("puzzle_subtype", "") or ""),
        )["badge_class"],
        "puzzle_display_label": _format_puzzle_display_label(
            str(problem_record["puzzle_type"]),
            str(problem_record.get("puzzle_subtype", "") or ""),
        ),
        "num_solvers_correct": int(status_record.get("num_solvers_correct", 0)),
        "solved_by_any": bool(status_record.get("solved_by_any", False)),
        "problem_status": (
            str(status_record["compare_status"])
            if status_record.get("compare_status")
            else _derive_problem_status(status_record, len(solver_names))
        ),
        "problem_status_label": _format_problem_status_label(
            str(status_record["compare_status"])
            if status_record.get("compare_status")
            else _derive_problem_status(status_record, len(solver_names))
        ),
        "total_solvers": int(status_record.get("num_applicable_solvers", len(solver_names)) or 0),
        "mode": "compare" if status_record.get("compare_status") else "single",
        "solver_details": solver_details,
    }


def _build_detail_link(
    problem_id: str | None,
    data_root: str,
    selected_problem_path: Path | None,
    result_roots: str,
    selected_result_directory: Path | None,
    selected_compare_directories: list[Path],
    selected_focus_directory: Path | None,
    query: str,
    status_filter: str,
    view_mode: str,
    analyze_focus: str,
    current_page: int,
    corpus_id: str | None,
    trace_id: str | None = None,
    diff_trace_id: str | None = None,
) -> str:
    return "?" + urlencode(
        _build_detail_query_params(
            problem_id=problem_id,
            data_root=data_root,
            selected_problem_path=selected_problem_path,
            result_roots=result_roots,
            selected_result_directory=selected_result_directory,
            selected_compare_directories=selected_compare_directories,
            selected_focus_directory=selected_focus_directory,
            query=query,
            status_filter=status_filter,
            view_mode=view_mode,
            analyze_focus=analyze_focus,
            current_page=current_page,
            corpus_id=corpus_id,
            trace_id=trace_id,
            diff_trace_id=diff_trace_id,
        ),
    )


def _build_problem_detail_link(
    problem_id: str,
    data_root: str,
    selected_problem_path: Path | None,
    result_roots: str,
    selected_result_directory: Path | None,
    selected_compare_directories: list[Path],
    selected_focus_directory: Path | None,
    query: str,
    status_filter: str,
    view_mode: str,
    analyze_focus: str,
    current_page: int,
) -> str:
    return "problem-detail?" + urlencode(
        _build_detail_query_params(
            problem_id=problem_id,
            data_root=data_root,
            selected_problem_path=selected_problem_path,
            result_roots=result_roots,
            selected_result_directory=selected_result_directory,
            selected_compare_directories=selected_compare_directories,
            selected_focus_directory=selected_focus_directory,
            query=query,
            status_filter=status_filter,
            view_mode=view_mode,
            analyze_focus=analyze_focus,
            current_page=current_page,
            corpus_id=None,
            trace_id=None,
            diff_trace_id=None,
        ),
    )


def _build_detail_query_params(
    problem_id: str | None,
    data_root: str,
    selected_problem_path: Path | None,
    result_roots: str,
    selected_result_directory: Path | None,
    selected_compare_directories: list[Path],
    selected_focus_directory: Path | None,
    query: str,
    status_filter: str,
    view_mode: str,
    analyze_focus: str,
    current_page: int,
    corpus_id: str | None,
    trace_id: str | None,
    diff_trace_id: str | None,
) -> list[tuple[str, str]]:
    params: list[tuple[str, str]] = [
        ("data_root", data_root),
        ("result_roots", result_roots),
        ("query", query),
        ("status", status_filter),
        ("view_mode", view_mode),
        ("analyze_focus", analyze_focus),
        ("page", str(current_page)),
    ]
    if problem_id is not None:
        params.append(("problem_id", problem_id))
    if corpus_id is not None:
        params.append(("corpus_id", corpus_id))
    if trace_id is not None:
        params.append(("trace_id", trace_id))
    if diff_trace_id is not None:
        params.append(("diff_trace_id", diff_trace_id))
    if selected_problem_path is not None:
        params.append(("problem_file", str(selected_problem_path)))
    if selected_result_directory is not None:
        params.append(("result_dir", str(selected_result_directory)))
    for compare_directory in selected_compare_directories:
        params.append(("compare_result_dirs", str(compare_directory)))
    if selected_focus_directory is not None:
        params.append(("focus_result_dir", str(selected_focus_directory)))
    return params


def _resolve_user_path(raw_path: str) -> Path:
    path = Path(raw_path).expanduser()
    if not path.is_absolute():
        path = REPO_ROOT / path
    return path.resolve()


def _display_path(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def _format_ratio(value: float) -> str:
    return f"{value * 100:.1f}%"


def _format_signed_ratio(value: float) -> str:
    return f"{value * 100:+.1f}%"


def _format_optional_ratio(value: float | None) -> str:
    if value is None:
        return "-"
    return _format_ratio(value)


def _compute_accuracy(status_frame: pd.DataFrame) -> float | None:
    if status_frame.empty:
        return None
    if "target_status" in status_frame.columns:
        return float(status_frame["target_status"].eq("correct").astype(float).mean())
    return float(status_frame["solved_by_any"].astype(float).mean())


def _none_if_na(value: object) -> str | None:
    if value is None or pd.isna(value):
        return None
    text = str(value)
    return text if text else None


def _puzzle_meta(puzzle_type: str) -> dict[str, str]:
    return PUZZLE_META.get(puzzle_type, PUZZLE_META["other"])


def _puzzle_subtype_meta(puzzle_type: str, puzzle_subtype: str) -> dict[str, str]:
    subtype_meta = PUZZLE_SUBTYPE_META.get(puzzle_type, {})
    return subtype_meta.get(puzzle_subtype, {"label": "", "badge_class": ""})


def _format_puzzle_display_label(puzzle_type: str, puzzle_subtype: str) -> str:
    puzzle_label = _puzzle_meta(puzzle_type)["label"]
    subtype_label = _puzzle_subtype_meta(puzzle_type, puzzle_subtype)["label"]
    if not subtype_label:
        return puzzle_label
    return f"{puzzle_label} / {subtype_label}"


def _derive_problem_status(record: dict[str, object], total_solvers: int) -> str:
    num_correct = int(record.get("num_solvers_correct", 0) or 0)
    num_applicable = int(record.get("num_applicable_solvers", total_solvers) or 0)
    if num_correct <= 0:
        return "unsolved"
    if num_applicable > 0 and num_correct == num_applicable:
        return "solved"
    return "partially_solved"


def _normalize_status_filter(status_filter: str, compare_mode: bool) -> str:
    if compare_mode:
        valid_statuses = {"all", "both_correct", "target_only_correct", "baseline_only_correct", "both_wrong"}
        return status_filter if status_filter in valid_statuses else "all"
    if status_filter in {"all", "solved", "unsolved"}:
        return status_filter
    return "all"


def _normalize_view_mode(view_mode: str, compare_mode: bool, corpus_enabled: bool) -> str:
    if view_mode == "tokenizer":
        return "tokenizer"
    if view_mode == "trace":
        return "trace"
    if compare_mode:
        return "grid"
    if view_mode == "corpus":
        return "corpus" if corpus_enabled else "grid"
    if view_mode in {"grid", "analyze"}:
        return view_mode
    return "grid"


def _normalize_analyze_focus(analyze_focus: str) -> str:
    if analyze_focus in {"worst", "best", "correct", "incorrect", "all"}:
        return analyze_focus
    return "worst"


def _normalize_page(page: str) -> int:
    try:
        return max(1, int(page))
    except (TypeError, ValueError):
        return 1


def _build_analyze_focus_options() -> list[dict[str, str]]:
    return [
        {"value": "worst", "label": "Worst"},
        {"value": "best", "label": "Best"},
        {"value": "correct", "label": "Correct"},
        {"value": "incorrect", "label": "Incorrect"},
        {"value": "all", "label": "All"},
    ]


def _build_status_options(compare_mode: bool) -> list[dict[str, str]]:
    if compare_mode:
        return [
            {"value": "all", "label": "All"},
            {"value": "target_only_correct", "label": "Target Only Correct"},
            {"value": "baseline_only_correct", "label": "Baseline Only Correct"},
            {"value": "both_correct", "label": "Both Correct"},
            {"value": "both_wrong", "label": "Both Wrong"},
        ]
    return [
        {"value": "all", "label": "All"},
        {"value": "solved", "label": "Solved"},
        {"value": "unsolved", "label": "Unsolved"},
    ]


def _build_compare_summary_rows(compare_summary_frame: pd.DataFrame, focus_label: str) -> list[dict[str, object]]:
    if compare_summary_frame.empty:
        return []

    sorted_frame = compare_summary_frame.sort_values(
        ["num_target_only_correct", "delta", "num_baseline_only_correct", "solver"],
        ascending=[False, False, True, True],
        ignore_index=True,
    )
    rows: list[dict[str, object]] = []
    for record in sorted_frame.to_dict(orient="records"):
        record["label"] = str(record["solver"])
        record["accuracy_label"] = _format_optional_ratio(float(record["accuracy"]))
        record["delta_label"] = _format_signed_ratio(float(record["delta"]))
        record["selected"] = str(record["solver"]) == focus_label
        rows.append(record)
    return rows


def _format_problem_status_label(status: str) -> str:
    labels = {
        "solved": "Solved",
        "partially_solved": "Partially Solved",
        "unsolved": "Unsolved",
        "both_correct": "Both Correct",
        "target_only_correct": "Target Only Correct",
        "baseline_only_correct": "Baseline Only Correct",
        "both_wrong": "Both Wrong",
    }
    return labels.get(status, status)


def _format_solver_status(status: str) -> str:
    labels = {
        "correct": "correct",
        "incorrect": "incorrect",
        "missing": "missing",
        "not_applicable": "n/a",
    }
    return labels.get(status, status)
