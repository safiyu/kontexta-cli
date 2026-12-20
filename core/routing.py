"""Target resolution, Laya auto-routing, ROCm auto-shift, and model catalog rendering."""

from __future__ import annotations

import asyncio
import inspect
from typing import Any, Dict, List

from ..config import DENSE_CODE_FAMILY, FAST_GIT_FAMILY
from ..terminal import say
from ..terminal.ui import UI
from .llamashift import get_llamashift_models


def resolve_target_alias(session: Any, alias_or_name: str) -> str:
    s = alias_or_name.lower().strip()
    if s in ("auto", "laya", "smart", "dynamic"):
        return "auto"
    if s in ("rocm", "amd", "9000", "gpu0"):
        return "9000"
    if s in ("cuda", "nvidia", "9002", "gpu1"):
        return "9002"
    if s == "9001":
        return "9001" if "9001" in session.endpoints and "9002" not in session.endpoints else "9002"
    if s in ("cloud", "gemini", "remote", "oauth"):
        return "cloud"
    if s in ("local", "default"):
        return "9000" if session.endpoints.get("9000", {}).get("status") == "online" else "9002"
    return s


def validate_target(session: Any, target: str) -> str:
    if target != "cloud" and target not in session.endpoints:
        raise ValueError(f"Unknown target '{target}'. Use auto, 9000 (rocm), 9002 (cuda) or cloud.")
    return target


def escalation_label(session: Any, target: str) -> str:
    if target == "cloud":
        return f"Cloud ({session.cloud_model})"
    ep = session.endpoints[target]
    return f"{ep['name']} [{ep['filename']}]"


async def route_auto(session: Any, prompt: str) -> str:
    """Laya System 1 decision pass for target 'auto'; returns a concrete target id."""
    if session.auto_shift:
        is_git, git_conf = session.laya.is_git_action(prompt)
        if is_git and session.endpoints["9000"]["status"] == "online":
            say.step(f"routed to ROCm (git action, laya {git_conf * 100:.0f}%)")
            say.detail(f"Laya System 1 (~33ms): Git Action -> AMD ROCm (Gemma 4 A4B Fast MoE), confidence {git_conf * 100:.1f}%")
            return "9000"
    is_build, build_conf = session.laya.is_build_action(prompt)
    if is_build:
        say.step(f"routed to CUDA (build and test, laya {build_conf * 100:.0f}%)")
        say.detail(f"Laya System 1 (~33ms): Build & Test Verification -> NVIDIA CUDA Subagent (:9002), confidence {build_conf * 100:.1f}%")
        return "9002"
    route_res = session.laya.route_prompt(prompt)
    if inspect.isawaitable(route_res):
        route_res = await route_res
    if hasattr(route_res, "recommended_target"):
        routed_id = route_res.recommended_target
        conf = round(1.0 - route_res.complexity_score, 3)
    else:
        routed_id, conf = route_res
    routed_id = session.resolve_target_alias(routed_id)
    if routed_id == "cloud":
        short, routed_name = "Cloud", f"Google Cloud ({session.cloud_model})"
    elif routed_id in session.endpoints:
        ep = session.endpoints[routed_id]
        fn = ep.get("filename") or ep.get("name_friendly") or "Unknown Model"
        short, routed_name = ep["name"].split(" ")[0], f"{ep['desc']} [{fn}]"
    else:
        short = routed_name = routed_id
    say.step(f"routed to {short} (laya {conf * 100:.0f}%)")
    say.detail(f"Laya System 1 (~33ms): 'choice' -> {routed_name}, confidence {conf * 100:.1f}%")
    return routed_id


async def autoshift_rocm_model(session: Any, prompt: str) -> None:
    """Hot-swaps the :9000 model (Gemma 4 MoE for git, Qwen Dense for dev activities/reasoning) when needed."""
    ep_9000 = session.endpoints.get("9000", {})
    is_online = (
        ep_9000.get("status") == "online"
        and (bool(ep_9000.get("model")) or bool(ep_9000.get("filename")) or bool(ep_9000.get("id")))
        and ep_9000.get("filename") != "[Offline / No Model Loaded]"
    )
    current = " ".join((ep_9000.get(k) or "").lower() for k in ("id", "filename", "name_friendly"))
    is_git, git_conf = session.laya.is_git_action(prompt)
    if is_git:
        if is_online and FAST_GIT_FAMILY in current:
            return
        say.step("git action: swapping :9000 to Gemma 4 A4B")
        say.detail(f"Laya Auto-Shift: git action detected (P={git_conf*100:.1f}%), hot-swapping for rapid execution")
        wanted = session.fast_git_model
    else:
        if is_online and DENSE_CODE_FAMILY in current:
            return
        catalog = await asyncio.to_thread(session.get_catalog)
        if not any(session.dense_code_model.lower() in m.get("id", "").lower() for m in catalog):
            return
        say.step("dev activity: swapping :9000 to Qwen 27B Dense")
        say.detail("Laya Auto-Shift: dev activity detected, switching to Qwen 27B Dense for code execution")
        wanted = session.dense_code_model
    if await session.switch_model(wanted):
        await asyncio.to_thread(session.refresh_endpoints)


def get_catalog(session: Any) -> List[Dict[str, Any]]:
    session.refresh_endpoints()
    ls_models = get_llamashift_models()
    catalog: List[Dict[str, Any]] = []

    for m in ls_models:
        port = str(m.get("port", "9000"))
        ep = session.endpoints.get(port)
        is_running = (m.get("status") == "running") or (
            ep is not None and ep.get("status") == "online" and ep.get("filename") == m.get("filename")
        )
        is_active = (session.active_target == port and is_running)

        devs = m.get("devices", [])
        dev_str = ", ".join(devs) if devs else ("ROCm0" if port == "9000" or "AMD" in m.get("gpu", "") else "CUDA0")
        gpu_desc = f"{m.get('gpu', 'Local GPU')} [{dev_str}] :{port}"

        catalog.append({
            "id": m.get("id", ""),
            "name": m.get("name", m.get("id", "")),
            "filename": m.get("filename", ""),
            "port": port,
            "status": "running" if is_running else "stopped",
            "gpu": m.get("gpu", "Local GPU"),
            "gpu_desc": gpu_desc,
            "devices": devs,
            "size": m.get("size", ""),
            "desc": m.get("desc", ""),
            "ctxSize": m.get("ctxSize", 0),
            "type": "local",
            "is_active": is_active,
            "dedicated": m.get("dedicated", False),
        })

    # Cloud Gemini entry
    is_cloud_active = (session.active_target == "cloud")
    catalog.append({
        "id": "cloud",
        "name": f"Gemini ({session.cloud_model})",
        "filename": session.cloud_model,
        "port": "cloud",
        "status": "online",
        "gpu": "Google Cloud",
        "gpu_desc": "Google Cloud [OAuth Session]",
        "devices": ["OAuth"],
        "size": "Cloud scale",
        "desc": "Gemini Multimodal Reasoning via Google Cloud OAuth",
        "type": "cloud",
        "is_active": is_cloud_active,
        "dedicated": False,
    })

    # Laya System 1 Auto-Routing entry
    is_auto_active = (session.active_target == "auto")
    catalog.append({
        "id": "auto",
        "name": "Laya System 1 Decision Engine",
        "filename": "ModernBERT-large (~421M)",
        "port": "auto",
        "status": "online",
        "gpu": "Dual-GPU Meta-Router",
        "gpu_desc": "Laya System 1 [/v1/systemone]",
        "devices": ["HTTP:8003"],
        "size": "~421M",
        "desc": "Dynamic Bayesian choice auto-routing in ~33ms",
        "type": "system",
        "is_active": is_auto_active,
        "dedicated": False,
    })

    return catalog


def print_models(session: Any) -> None:
    catalog = session.get_catalog()
    rows = []
    for idx, item in enumerate(catalog, 1):
        st = item["status"].upper()
        st_str = f"{UI.GREEN}● {st}{UI.RST}" if st in ("RUNNING", "ONLINE") else f"{UI.GRAY}○ {st}{UI.RST}"
        if item["is_active"]:
            st_str += f" {UI.AMBER_BOLD}★ ACTIVE{UI.RST}"
        gpu_text = item["gpu_desc"]
        if "9000" in gpu_text or "ROCm" in gpu_text:
            dev_styled = f"{UI.ROCM}{gpu_text}{UI.RST}"
        elif "9002" in gpu_text or "CUDA" in gpu_text:
            dev_styled = f"{UI.CUDA}{gpu_text}{UI.RST}"
        elif "Cloud" in gpu_text:
            dev_styled = f"{UI.CLOUD}{gpu_text}{UI.RST}"
        else:
            dev_styled = f"{UI.LAYA}{gpu_text}{UI.RST}"
        size_tag = f" ({item['size']})" if item.get("size") else ""
        rows.append([
            str(idx),
            item["id"],
            st_str,
            dev_styled,
            f"{UI.WHITE}{item['name']}{UI.RST}{UI.GRAY}{size_tag}{UI.RST}",
            item.get("desc") or "",
        ])
    say.group("Models and endpoints")
    say.table("", ["#", "ID", "Status", "Device and port", "Model", "Specialty"], rows)
    say.dim("Select with /model <# or id>, or send a one-shot with @<id> <prompt>. Inactive models hot-swap automatically.")
