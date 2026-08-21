"""Feedback CRUD routes."""

import glob
import logging
import os
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from server import session

logger = logging.getLogger("clif.feedback")
from server.services import cache_service
from modules.utils.output_paths import OUTPUT_ROOT
from modules.utils.feedback import (
    create_feedback_structure,
    update_user_decision,
    save_feedback,
    load_feedback,
    get_feedback_summary,
    create_error_id,
    ensure_mcide_subdecisions,
    prune_orphan_decisions,
)

router = APIRouter(prefix="/api", tags=["feedback"])


class FeedbackUpdate(BaseModel):
    error_id: str
    decision: str  # 'accepted', 'rejected', 'pending'
    reason: str = ''
    # Set when updating a single sub-value on a multi-value MCIDE error.
    value_key: str | None = None


def _load_error_issues(name: str) -> list:
    """Return the reviewable error issues for a table, used for MCIDE sub-value
    migration of disk-loaded feedback."""
    from modules.cli.pdf_generator import _collect_dqa_issues
    validation = None
    cached = cache_service.get(name)
    if cached and cached.get("validation"):
        validation = cached["validation"]
    else:
        import json
        from modules.utils.output_paths import validation_json_reports_dir
        dqa_path = str(validation_json_reports_dir() / f'{name}_dqa.json')
        if os.path.exists(dqa_path):
            try:
                with open(dqa_path, 'r', encoding='utf-8') as f:
                    validation = json.load(f)
            except (OSError, ValueError):
                validation = None
    if validation is None:
        return []
    _, all_issues = _collect_dqa_issues(validation)
    return [i for i in all_issues if i.get('severity') == 'error']


def _get_pending_feedback() -> dict:
    """Get the pending feedback dict from session, creating if needed."""
    pending = session.get("pending_feedback")
    if pending is None:
        pending = {}
        session.set("pending_feedback", pending)
    return pending


def _resolve_feedback(name: str, config: dict):
    """Load feedback from: pending session → disk → validation cache → DQA JSON."""
    output_dir = (config.get('output_dir') or str(OUTPUT_ROOT))

    # 1. Check in-memory pending feedback (from PUT calls)
    pending = _get_pending_feedback()
    if name in pending:
        return pending[name]

    # 2. Try loading from disk
    feedback = load_feedback(output_dir, name)
    if feedback is not None:
        # Auto-upgrade old files: multi-value MCIDE errors now carry
        # per-value sub-decisions. ensure_mcide_subdecisions is a no-op if
        # the file is already in the new schema.
        issues = _load_error_issues(name)
        if issues:
            ensure_mcide_subdecisions(feedback, issues)
            # Drop decisions left over from a prior validation run whose
            # message (and thus error_id) no longer matches any current
            # issue — these are never rendered but still counted, showing up
            # as a phantom, unclearable "pending" atom.
            prune_orphan_decisions(feedback, issues)
        return feedback

    # 3. Try creating from validation cache
    cached = cache_service.get(name)
    if cached and cached.get("validation"):
        return create_feedback_structure(cached["validation"], name)

    # 4. Try creating from validation JSON report on disk
    import os, json
    from modules.utils.output_paths import validation_json_reports_dir
    dqa_path = str(validation_json_reports_dir() / f'{name}_dqa.json')
    if os.path.exists(dqa_path):
        with open(dqa_path, 'r', encoding='utf-8') as f:
            validation_data = json.load(f)
        return create_feedback_structure(validation_data, name)

    return None


@router.get("/feedback/{name}")
async def get_feedback(name: str):
    """Return feedback for a table (from disk or generated from validation)."""
    config = session.get("config") or {}
    feedback = _resolve_feedback(name, config)
    if feedback is None:
        raise HTTPException(404, f"No feedback available for {name}")
    return feedback


@router.put("/feedback/{name}")
async def update_feedback(name: str, body: FeedbackUpdate):
    """Update a single feedback decision for a table."""
    config = session.get("config") or {}
    feedback = _resolve_feedback(name, config)
    if feedback is None:
        raise HTTPException(404, f"No feedback available for {name}")

    feedback = update_user_decision(
        feedback, body.error_id, body.decision, body.reason, body.value_key
    )

    # Store in session so save endpoint can find it
    _get_pending_feedback()[name] = feedback
    cache_service.update_feedback(name, feedback)
    logger.info(
        "Updated feedback for %s: error_id=%s decision=%s%s",
        name, body.error_id, body.decision,
        f" value_key={body.value_key}" if body.value_key else "",
    )

    return {"status": "updated", "summary": get_feedback_summary(feedback)}


@router.post("/feedback/{name}/save")
async def save_feedback_to_disk(name: str):
    """Persist current feedback to disk and regenerate the table's PDF report."""
    config = session.get("config") or {}
    output_dir = (config.get('output_dir') or str(OUTPUT_ROOT))

    feedback = _resolve_feedback(name, config)
    if feedback is None:
        raise HTTPException(404, f"No feedback to save for {name}")

    filepath = save_feedback(feedback, output_dir, name)
    cache_service.update_feedback(name, feedback)
    # Clear from pending now that it's persisted
    _get_pending_feedback().pop(name, None)
    logger.info("Saved feedback to disk for %s: %s", name, filepath)

    # Auto-regenerate the PDF report with updated feedback
    report_regenerated = False
    try:
        from server.routes.reports_routes import _regenerate_table_pdf
        report_regenerated = _regenerate_table_pdf(name, config)

        # Also regenerate the combined report
        if report_regenerated:
            from server.routes.reports_routes import ALL_TABLES
            from modules.reports.combined_report_generator import generate_combined_report
            generate_combined_report(
                output_dir, ALL_TABLES,
                config.get('site_name'), config.get('timezone', 'UTC'),
            )
    except Exception as e:
        logger.warning("Report regeneration failed for %s: %s", name, e)

    return {
        "status": "saved",
        "filepath": filepath,
        "report_regenerated": report_regenerated,
    }


@router.delete("/feedback")
async def clear_all_feedback():
    """Delete all feedback files, clear session state, and regenerate combined report."""
    from modules.utils.output_paths import validation_feedback_dir
    config = session.get("config") or {}
    output_dir = (config.get('output_dir') or str(OUTPUT_ROOT))
    results_dir = str(validation_feedback_dir())

    # 1. Delete all *_validation_response.json files from disk
    pattern = os.path.join(results_dir, "*_validation_response.json")
    deleted_files = glob.glob(pattern)
    for f in deleted_files:
        os.remove(f)

    tables_cleared = len(deleted_files)
    logger.info("Deleted %d feedback files from %s", tables_cleared, results_dir)

    # 2. Clear pending_feedback dict in session
    session.set("pending_feedback", {})

    # 3. Clear feedback from each table's cached entry
    store = session.get_store()
    analyzed = store.get("analyzed_tables", {})
    for table_name, entry in analyzed.items():
        entry.pop("feedback", None)
        entry.pop("feedback_updated", None)

    # 4. Regenerate per-table PDFs (without feedback) and the combined report
    try:
        from server.routes.reports_routes import ALL_TABLES, _regenerate_table_pdf
        from modules.reports.combined_report_generator import generate_combined_report
        pdfs_regenerated = 0
        for name in ALL_TABLES:
            if _regenerate_table_pdf(name, config):
                pdfs_regenerated += 1
        logger.info("Regenerated %d per-table PDFs after feedback clear", pdfs_regenerated)
        generate_combined_report(
            output_dir, ALL_TABLES,
            config.get("site_name"), config.get("timezone", "UTC"),
        )
    except Exception as e:
        logger.warning("Report regeneration after feedback clear failed: %s", e)

    return {"status": "cleared", "tables_cleared": tables_cleared}
