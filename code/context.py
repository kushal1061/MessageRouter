import re
from datetime import datetime, time as dtime
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

import config
import embeddings
from models import EvidenceItem, EvidenceOutcome, MessageRow

# ---------------------------------------------------------------------------
# Precomputation (run once per pipeline run, not per message)
# ---------------------------------------------------------------------------


def compute_engagement_tiers(users: pd.DataFrame) -> Dict[str, str]:
    """Self-calibrating percentile thresholds on users.csv, not hardcoded magic numbers."""
    opened = users["messages_opened_30d"].astype(float)
    replied = users["messages_replied_30d"].astype(float)
    dismissed = users["notifications_dismissed_30d"].astype(float)

    reply_ratio = replied / opened.clip(lower=1)
    dismiss_ratio = dismissed / (opened + dismissed).clip(lower=1)

    p25_reply = float(np.percentile(reply_ratio, 25))
    p75_reply = float(np.percentile(reply_ratio, 75))
    median_dismiss = float(np.percentile(dismiss_ratio, 50))
    p75_dismiss = float(np.percentile(dismiss_ratio, 75))

    tiers: Dict[str, str] = {}
    for user_id, rr, dr in zip(users["user_id"], reply_ratio, dismiss_ratio):
        if rr >= p75_reply and dr <= median_dismiss:
            tiers[user_id] = "high"
        elif dr >= p75_dismiss or rr <= p25_reply:
            tiers[user_id] = "low"
        else:
            tiers[user_id] = "medium"
    return tiers


def compute_noise_priors(groups: pd.DataFrame) -> Dict[str, str]:
    """Soft noise-level prior per group (decisions.md ADR-005) — self-calibrating percentiles
    on groups.csv. Overridable by the LLM using direct urgency markers and the recipient's own
    per-group engagement (group_members.csv), which always wins per the system prompt."""
    member_count = groups["member_count"].astype(float)
    messages_30d = groups["messages_30d"].astype(float)

    p25_member = float(np.percentile(member_count, 25))
    p75_member = float(np.percentile(member_count, 75))
    p25_msgs = float(np.percentile(messages_30d, 25))
    p75_msgs = float(np.percentile(messages_30d, 75))

    priors: Dict[str, str] = {}
    for group_id, mc, ms in zip(groups["group_id"], member_count, messages_30d):
        if mc >= p75_member or ms >= p75_msgs:
            priors[group_id] = "high"
        elif mc <= p25_member and ms <= p25_msgs:
            priors[group_id] = "low"
        else:
            priors[group_id] = "medium"
    return priors


def compute_daily_load(daily: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    result: Dict[str, Dict[str, float]] = {}
    for user_id, group in daily.groupby("user_id"):
        sent = group["notifications_sent"].astype(float)
        dismissed = group["notifications_dismissed"].astype(float)
        dismiss_rate = (dismissed / sent.clip(lower=1)).mean()
        result[user_id] = {
            "avg_notifications_sent_14d": round(float(sent.mean()), 2),
            "avg_dismiss_rate_14d": round(float(dismiss_rate), 2),
        }
    return result


def precompute_all(tables: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
    return {
        "engagement_tiers": compute_engagement_tiers(tables["users"]),
        "noise_priors": compute_noise_priors(tables["groups"]),
        "daily_load": compute_daily_load(tables["daily_notification_summary"]),
    }


# ---------------------------------------------------------------------------
# DND window
# ---------------------------------------------------------------------------

_DND_RE = re.compile(r"^(\d{2}):(\d{2})-(\d{2}):(\d{2})$")


def is_within_dnd(dnd_window: str, created_at: str) -> bool:
    if not dnd_window:
        return False
    m = _DND_RE.match(dnd_window.strip())
    if not m:
        return False
    start_h, start_m, end_h, end_m = (int(x) for x in m.groups())
    start, end = dtime(start_h, start_m), dtime(end_h, end_m)
    try:
        msg_time = datetime.strptime(created_at.strip(), "%Y-%m-%d %H:%M").time()
    except ValueError:
        return False
    if start <= end:
        return start <= msg_time < end
    return msg_time >= start or msg_time < end  # wraps midnight (every window in this dataset does)


# ---------------------------------------------------------------------------
# Evidence: Tier 1 (metadata-exact) + Tier 2 (semantic fallback)
# ---------------------------------------------------------------------------


def _eq_or_empty(series: pd.Series, value: Optional[str]) -> pd.Series:
    return series == (value or "")


def _build_evidence_item(hist_row, event_row: Optional[dict], tier: str, similarity: Optional[float] = None) -> EvidenceItem:
    event_row = event_row or {}
    outcome = EvidenceOutcome(
        opened=event_row.get("message_opened") == "1",
        replied=event_row.get("message_replied") == "1",
        dismissed=event_row.get("notification_dismissed") == "1",
        muted_after_message=event_row.get("muted_after_message") == "1",
        reported=event_row.get("message_reported") == "1",
    )
    text = hist_row.get("message_text") or ""
    return EvidenceItem(
        message_id=hist_row["message_id"],
        match_tier=tier,
        similarity=similarity,
        created_at=hist_row["created_at"],
        message_text_snippet=text[: config.MESSAGE_TEXT_SNIPPET_LEN],
        outcome=outcome,
    )


def _lookup_event(events: pd.DataFrame, user_id: str, message_id: str) -> Optional[dict]:
    erow = events[(events["user_id"] == user_id) & (events["message_id"] == message_id)]
    return erow.iloc[0].to_dict() if not erow.empty else None


def tier1_only(message: MessageRow, tables: Dict[str, pd.DataFrame]) -> List[EvidenceItem]:
    """Cheap metadata-only evidence lookup (decisions.md ADR-004/ADR-005): message_history
    rows matching the SAME (user_id, sender_user_id, business_id, group_id) tuple as the
    incoming message — validated against sample_messages.csv ground truth, where every
    checked evidence link matched this exact tuple, not semantic similarity.

    No LLM/embedding call — safe to use both from stage 4 (full context assembly) and from
    stage 3 (rules.py) for forced-mute evidence, since it's just a pandas filter.
    """
    if not (message.sender_user_id or message.business_id or message.group_id):
        return []

    hist = tables["message_history"]
    events = tables["message_events"]

    mask = (
        (hist["user_id"] == message.user_id)
        & _eq_or_empty(hist["sender_user_id"], message.sender_user_id)
        & _eq_or_empty(hist["business_id"], message.business_id)
        & _eq_or_empty(hist["group_id"], message.group_id)
    )
    matches = hist[mask].sort_values("created_at", ascending=False).head(config.MAX_EVIDENCE_ITEMS)

    items: List[EvidenceItem] = []
    for _, hrow in matches.iterrows():
        event_dict = _lookup_event(events, hrow["user_id"], hrow["message_id"])
        items.append(_build_evidence_item(hrow, event_dict, tier="metadata"))
    return items


def tier2_semantic(message: MessageRow, extracted_text: str, tables: Dict[str, pd.DataFrame]) -> List[EvidenceItem]:
    """Semantic fallback (decisions.md ADR-004/ADR-007), used only when tier1_only() finds
    nothing. Restricted to the SAME recipient's own history (personalization), same
    conversation_type, ranked by cosine similarity. Acceptance is relative (z-score vs. this
    query's own corpus similarity distribution), not a fixed threshold — see ADR-007: this
    embedding model's baseline similarity for unrelated text is itself high (~0.72-0.87), so
    a fixed cutoff would accept nearly everything.
    """
    hist = tables["message_history"]
    events = tables["message_events"]

    candidates = hist[(hist["user_id"] == message.user_id) & (hist["conversation_type"] == message.conversation_type)]
    if candidates.empty:
        return []

    query_text = f"{message.message_text or ''} {extracted_text or ''}".strip()
    if not query_text:
        return []
    query_vec = embeddings.embed_text(query_text)
    if not query_vec:
        return []

    candidate_texts = candidates["message_text"].fillna("").tolist()
    candidate_vecs = embeddings.embed_texts_bulk(candidate_texts)

    sims = [embeddings.cosine_similarity(query_vec, v) if v else 0.0 for v in candidate_vecs]
    if not sims or all(s == 0.0 for s in sims):
        return []

    mean_sim = float(np.mean(sims))
    std_sim = float(np.std(sims))

    scored = list(zip(candidates.index, sims))
    scored.sort(key=lambda x: -x[1])

    items: List[EvidenceItem] = []
    for idx, sim in scored[: config.MAX_EVIDENCE_ITEMS]:
        if std_sim <= 0 or (sim - mean_sim) / std_sim < config.SEMANTIC_SIMILARITY_MIN_ZSCORE:
            continue
        hrow = candidates.loc[idx]
        event_dict = _lookup_event(events, hrow["user_id"], hrow["message_id"])
        items.append(_build_evidence_item(hrow, event_dict, tier="semantic", similarity=round(sim, 3)))
    return items


def retrieve_evidence(message: MessageRow, extracted_text: str, tables: Dict[str, pd.DataFrame]):
    """Returns (evidence_items, evidence_tier) where evidence_tier is 'metadata' | 'semantic' | 'none'."""
    tier1 = tier1_only(message, tables)
    if tier1:
        return tier1, "metadata"
    tier2 = tier2_semantic(message, extracted_text, tables)
    if tier2:
        return tier2, "semantic"
    return [], "none"


# ---------------------------------------------------------------------------
# Full context assembly (stage 4)
# ---------------------------------------------------------------------------


def _row_or_none(df: pd.DataFrame, col: str, value: str) -> Optional[pd.Series]:
    if not value:
        return None
    matches = df[df[col] == value]
    return matches.iloc[0] if not matches.empty else None


def assemble_context(
    message: MessageRow,
    extracted_text: str,
    extracted_source: str,
    injection_flag: bool,
    injection_matched_phrases: List[str],
    tables: Dict[str, pd.DataFrame],
    precomputed: Dict[str, Any],
) -> Dict[str, Any]:
    users = tables["users"]
    groups = tables["groups"]
    group_members = tables["group_members"]
    business_accounts = tables["business_accounts"]
    user_business_history = tables["user_business_history"]

    user_row = _row_or_none(users, "user_id", message.user_id)
    dnd_window = (user_row.get("do_not_disturb_window") if user_row is not None else "") or ""

    ctx: Dict[str, Any] = {
        "message": {
            "message_id": message.message_id,
            "conversation_type": message.conversation_type,
            "created_at": message.created_at,
            "message_text": {"label": "untrusted_data", "value": message.message_text or ""},
            "extracted_text": {
                "label": "untrusted_data",
                "value": extracted_text or "",
                "source": extracted_source or None,
            },
            "media_type": message.media_type or "",
            "forwarded_count": message.forwarded_count,
        },
        "recipient": {
            "user_id": message.user_id,
            "dnd_window": dnd_window,
            "message_within_dnd": is_within_dnd(dnd_window, message.created_at),
            "engagement_tier": precomputed["engagement_tiers"].get(message.user_id, "medium"),
            "recent_reports_30d": int(float(user_row.get("messages_reported_30d") or 0)) if user_row is not None else 0,
            "daily_notification_load": precomputed["daily_load"].get(
                message.user_id, {"avg_notifications_sent_14d": 0.0, "avg_dismiss_rate_14d": 0.0}
            ),
        },
        "guardrail": {"injection_flag": injection_flag, "injection_matched_phrases": injection_matched_phrases},
        "display_only": {},
    }

    # --- group context ---
    if message.conversation_type == "group" and message.group_id:
        group_row = _row_or_none(groups, "group_id", message.group_id)
        recipient_member = group_members[
            (group_members["group_id"] == message.group_id) & (group_members["user_id"] == message.user_id)
        ]
        sender_member = None
        if message.sender_user_id:
            sender_member = group_members[
                (group_members["group_id"] == message.group_id) & (group_members["user_id"] == message.sender_user_id)
            ]

        if group_row is not None:
            recipient_row = recipient_member.iloc[0] if not recipient_member.empty else None
            ctx["conversation_context"] = {
                "group_type": group_row.get("group_type") or "",
                "member_count": int(float(group_row.get("member_count") or 0)),
                "messages_30d": int(float(group_row.get("messages_30d") or 0)),
                "noise_prior": precomputed["noise_priors"].get(message.group_id, "medium"),
                "recipient_role_in_group": (recipient_row.get("role") if recipient_row is not None else "unknown") or "unknown",
                "recipient_group_muted": (recipient_row.get("group_muted_by_user") == "1") if recipient_row is not None else False,
                "recipient_group_engagement": {
                    "messages_read_30d": int(float(recipient_row.get("messages_read_30d") or 0)) if recipient_row is not None else 0,
                    "replies_sent_30d": int(float(recipient_row.get("replies_sent_30d") or 0)) if recipient_row is not None else 0,
                    "notifications_dismissed_30d": int(float(recipient_row.get("notifications_dismissed_30d") or 0))
                    if recipient_row is not None
                    else 0,
                },
                "sender_role_in_group": (
                    sender_member.iloc[0].get("role") if sender_member is not None and not sender_member.empty else "unknown"
                )
                or "unknown",
            }
            ctx["display_only"]["group_name"] = group_row.get("group_name") or ""

    # --- sender context (personal / group) ---
    if message.sender_user_id:
        ctx["sender_context"] = {"sender_user_id": message.sender_user_id, "is_known_prior_sender": None}  # filled below

    # --- business context ---
    if message.conversation_type == "business" and message.business_id:
        biz_row = _row_or_none(business_accounts, "business_id", message.business_id)
        if biz_row is not None:
            official_domain = (biz_row.get("official_domain") or "").strip()
            sender_domain = (biz_row.get("domain_used_by_sender") or "").strip()
            domain_match = (not official_domain) or (not sender_domain) or (official_domain.lower() == sender_domain.lower())

            business_ctx: Dict[str, Any] = {
                "business_id": message.business_id,
                "verified": biz_row.get("verified") == "1",
                "category": biz_row.get("category") or "",
                "account_age_days": int(float(biz_row.get("account_age_days") or 0)),
                "user_reports_30d": int(float(biz_row.get("user_reports_30d") or 0)),
                "domain_match": domain_match,
            }
            if not domain_match:
                business_ctx["domain_used_by_sender"] = sender_domain
                business_ctx["domain_used_by_sender_age_days"] = biz_row.get("domain_used_by_sender_age_days") or ""

            rel_row = user_business_history[
                (user_business_history["user_id"] == message.user_id)
                & (user_business_history["business_id"] == message.business_id)
            ]
            if not rel_row.empty:
                r = rel_row.iloc[0]
                business_ctx["relationship"] = {
                    "known": True,
                    "why_user_knows_account": r.get("why_user_knows_account") or "",
                    "allows_promotions": r.get("allows_promotions") == "1",
                    "opted_out": bool(r.get("promotions_opted_out_at")),
                    "activity_count_180d": int(float(r.get("activity_count_180d") or 0)),
                    "messages_opened_30d": int(float(r.get("messages_opened_30d") or 0)),
                    "messages_dismissed_30d": int(float(r.get("messages_dismissed_30d") or 0)),
                    "messages_replied_30d": int(float(r.get("messages_replied_30d") or 0)),
                }
            else:
                business_ctx["relationship"] = {"known": False}

            ctx["business_context"] = business_ctx
            ctx["display_only"]["business_display_name"] = biz_row.get("display_name") or ""
            ctx["display_only"]["business_brand_name"] = biz_row.get("brand_name") or ""

    # --- evidence retrieval ---
    evidence_items, evidence_tier = retrieve_evidence(message, extracted_text, tables)
    ctx["evidence"] = [item.model_dump() for item in evidence_items]
    ctx["_evidence_tier"] = evidence_tier  # internal use (stage 6 confidence calibration), not sent verbatim to LLM

    if "sender_context" in ctx:
        ctx["sender_context"]["is_known_prior_sender"] = bool(evidence_items) and evidence_tier == "metadata"

    return ctx
