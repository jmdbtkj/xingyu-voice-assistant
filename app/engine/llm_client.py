"""流式大模型客户端：支持本地 llama-server 与 OpenAI 兼容 API、多轮工具历史保真、假动作拦截与双模工具调用。"""

from __future__ import annotations

import contextlib
import datetime
import json
import re
import threading
import time
import urllib.parse
from typing import Any, Callable

import httpx

from app.config import AppConfig
from app.diagnostics import write_app_log
from app.engine.llama_server import LlamaServerManager
from app.tools.local_tools import resolve_custom_app_alias, split_multi_app_names
from app.tools.registry import ConfirmCallback, ToolRegistry
from app.tools.web_tools import (
    WebIntentDecision,
    _build_effective_search_query,
    decide_web_action,
)

_TOOL_TAG_RE = re.compile(r"\[\[TOOL:([a-zA-Z0-9_]+)\|(\{.*?\})\]\]", flags=re.S)

_REFUSAL_HINTS = (
    "无法打开",
    "无法关闭",
    "无法操作",
    "无法控制",
    "无法调节",
    "无法直接",
    "不能直接",
    "没有权限",
    "作为人工智能",
    "作为ai",
    "无法访问你的电脑",
    "无法访问您的电脑",
)

_FAKE_ACTION_RE = re.compile(
    r"(正在|已|已经|马上|立刻|帮你|帮您|为你|为您).{0,18}"
    r"(打开|启动|开启|关闭|关掉|播放|放歌|刷歌|暂停|恢复|继续|切歌|切换|加载|调节|调大|调小|设为|静音|取消静音|锁屏|关屏|添加|加入|标记|收藏)"
    r"|(已经打开了|已打开|已经关闭了|已关闭|已经暂停了|已暂停|已添加到我喜欢|已收藏)"
)

_EXTRACT_SONG_PLAY_RE = re.compile(
    r"(?:(?:用|在|打开)\s*(?:qq音乐|q\s*音乐|网易云音乐|网易云|音乐)?\s*)?"
    r"(?:帮我|给我|请|麻烦)?(?:播放|放一首|放首|放点|放一下|来一首|来首|来点|听一首|听一下|听点|我想听|想听|点一首|点歌)\s*(.+)$",
    flags=re.I,
)

_GENERAL_MUSIC_PLAY_RE = re.compile(
    r"(?:播放音乐|播放歌曲|放音乐|放歌|放点歌|放点音乐|来点歌|来点音乐|听歌|听音乐|我想听歌|想听歌|我想听音乐|想听音乐|"
    r"刷歌|刷歌模式|随便放(?:一?首|点)?(?:歌|音乐)|随便听听|打开\s*(?:qq音乐|q\s*音乐|音乐)\s*(?:并|然后|并且)?\s*(?:播放|放歌|听歌|刷歌))",
    flags=re.I,
)

_DIRECT_MUSIC_PREFIX_RE = re.compile(
    r"^(?:(?:可达鸭|可达呀|小星|你好|您好|请问|帮我|帮一下|给我|麻烦|请|快|立刻|马上)[，,、\s]*)+",
    flags=re.I,
)
_DIRECT_MUSIC_SUFFIX_RE = re.compile(r"(?:一下|吧|呀|啊|呢|哦|哈|咯|啦|！|!|。|？|\?|，|,|\s)+$")

_DIRECT_PAUSE_RE = re.compile(
    r"^(?:把)?(?:音乐|歌曲|歌|qq音乐|q\s*音乐|网易云音乐|网易云|刷歌)?\s*(?:暂停|停下来|停止播放|停止音乐|别放了|别播了)$"
    r"|^(?:暂停|停止)\s*(?:播放|音乐|歌曲|歌|qq音乐|q\s*音乐|网易云音乐|网易云|放歌|听歌|刷歌)$"
    r"|^停$",
    flags=re.I,
)
_DIRECT_RESUME_RE = re.compile(
    r"^(?:继续|恢复)\s*(?:播放|放歌|听歌|听|放|音乐|歌曲|刷歌)(?:音乐|歌曲|歌)?$",
    flags=re.I,
)
_DIRECT_BARE_PLAY_RE = re.compile(r"^(?:开始)?播放$", flags=re.I)
_DIRECT_SHUAGE_PLAY_RE = re.compile(
    r"^(?:(?:打开|启动|开|用|在)\s*(?:qq音乐|q\s*音乐|网易云音乐|网易云|音乐)\s*(?:并|然后|并且|去|来)?)?"
    r"(?:播放音乐|播放歌曲|播一?首歌|播歌|放音乐|放歌|放一?首歌|放点歌|放点音乐|来一?首歌|来点歌|来点音乐|"
    r"听歌|听一?首歌|听音乐|我想听一?首歌|想听一?首歌|我想听歌|想听歌|我想听音乐|想听音乐|点一?首歌|"
    r"(?:开始|打开|开启|进入|去|启动)?刷歌(?:模式|功能)?|"
    r"随便放(?:一?首|点)?(?:歌|音乐)|随便听听|播放好听的(?:歌|音乐)|放点好听的(?:歌|音乐)|"
    r"播放\s*(?:qq音乐|q\s*音乐)|打开\s*(?:qq音乐|q\s*音乐|音乐)\s*(?:播放|放歌|听歌|刷歌))$",
    flags=re.I,
)
_DIRECT_NEXT_RE = re.compile(r"^(?:切|换|跳到|播放)?(?:下一[首曲](?:歌)?|切歌|换一?首歌)$", flags=re.I)
_DIRECT_PREV_RE = re.compile(r"^(?:切|换|回到|播放)?上一[首曲](?:歌)?$", flags=re.I)
_DIRECT_LIKE_RE = re.compile(
    r"^(?:(?:把|将)(?:(?:当前|现在|正在)(?:播放的?)?|(?:这[一]?[首曲])|(?:当前|正在播放的?)这[一]?[首曲])(?:歌|歌曲|音乐)?)?"
    r"(?:(?:添加|加入|加|放|收藏|标记|标|设)(?:到|进|入|为|成)?(?:我的?喜欢|喜欢)(?:的?(?:列表|歌单|歌曲|音乐|歌))?(?:里|中)?"
    r"|(?:点亮?|加个?|打上?)红心"
    r"|收藏(?:(?:这[一]?[首曲]|当前(?:播放的?)?|正在播放的?)(?:歌|歌曲|音乐)|这[一]?[首曲]|歌曲|音乐|起来)"
    r"|(?:我)?喜欢(?:这[一]?[首曲](?:歌|歌曲|音乐)?|(?:当前|正在播放的?)(?:这[一]?[首曲])?(?:歌|歌曲|音乐)))$",
    flags=re.I,
)


_DIRECT_SONG_EXCLUDE_RE = re.compile(
    r"(是谁|谁唱|怎么唱|歌词|好听吗|什么时候|哪年|发行|简介|背景|然后|并且|顺便|还有|吗$|[？?])"
)
_DIRECT_PLAY_ARTIST_ONLY_RE = re.compile(
    r"^(?:(?:用|在|打开)\s*(?:qq音乐|q\s*音乐|网易云音乐|网易云|音乐)?\s*)?"
    r"(?:播放|放一首|放首|放点|放一下|来一首|来首|来点|听一首|听一下|听点|我想听|想听|点一首|点歌)\s*"
    r"([\u4e00-\u9fa5A-Za-z0-9·]{1,12})的(?:全部|所有|热门|经典|精选)?(?:歌曲|歌|音乐)$",
    flags=re.I,
)


def decide_direct_music_action(user_text: str) -> tuple[str, dict[str, Any]] | None:
    """Tier-1 确定性音乐播控快车道：对明确的播放音乐/点歌/刷歌/暂停/继续/切歌/添加到我喜欢指令直达 play_music，毫秒级响应。"""
    raw = (user_text or "").strip()
    if not raw or len(raw) > 36:
        return None
    cleaned = _DIRECT_MUSIC_PREFIX_RE.sub("", raw).strip()
    cleaned = _DIRECT_MUSIC_SUFFIX_RE.sub("", cleaned).strip()
    if not cleaned:
        return None

    app_name = "网易云音乐" if ("网易云" in cleaned or "cloudmusic" in cleaned.lower()) else "QQ音乐"

    if _DIRECT_PAUSE_RE.fullmatch(cleaned):
        return ("play_music", {"action": "pause", "app_name": app_name})
    if _DIRECT_RESUME_RE.fullmatch(cleaned):
        return ("play_music", {"action": "resume", "app_name": app_name})
    if _DIRECT_BARE_PLAY_RE.fullmatch(cleaned):
        return ("play_music", {"action": "resume_or_shuage", "app_name": app_name})
    if _DIRECT_SHUAGE_PLAY_RE.fullmatch(cleaned):
        return ("play_music", {"action": "play", "song": "", "artist": "", "app_name": app_name})
    if _DIRECT_NEXT_RE.fullmatch(cleaned):
        return ("play_music", {"action": "next", "app_name": app_name})
    if _DIRECT_PREV_RE.fullmatch(cleaned):
        return ("play_music", {"action": "previous", "app_name": app_name})
    if _DIRECT_LIKE_RE.fullmatch(cleaned):
        return ("play_music", {"action": "like", "app_name": app_name})

    # 具体点歌 / 歌手全曲直达（排除歌词、问句与复合指令）
    if not _DIRECT_SONG_EXCLUDE_RE.search(cleaned):
        m_art = _DIRECT_PLAY_ARTIST_ONLY_RE.fullmatch(cleaned)
        if m_art:
            artist = m_art.group(1).strip()
            if artist and artist not in ("好听", "流行", "经典", "热门", "轻", "纯", "舒缓"):
                return ("play_music", {"action": "play", "song": "", "artist": artist, "app_name": app_name})

        m_song = _EXTRACT_SONG_PLAY_RE.fullmatch(cleaned)
        if m_song:
            raw_part = m_song.group(1).strip("《》\"'“” ")
            if raw_part and len(raw_part) <= 22 and raw_part.lower() not in (
                "音乐", "歌", "歌曲", "qq音乐", "q音乐", "网易云音乐", "刷歌", "刷歌模式",
                "视频", "电影", "新闻", "相声", "故事", "播客", "广播",
            ):
                if "的" in raw_part:
                    art_cand, song_cand = raw_part.split("的", 1)
                    art_cand = art_cand.strip()
                    song_cand = song_cand.strip("《》\"'“” ")
                    if 1 <= len(art_cand) <= 10 and 1 <= len(song_cand) <= 16:
                        return (
                            "play_music",
                            {"action": "play", "song": song_cand, "artist": art_cand, "app_name": app_name},
                        )
                return ("play_music", {"action": "play", "song": raw_part, "artist": "", "app_name": app_name})
    return None


_DIRECT_TIME_RE = re.compile(
    r"^(?:现在)?(?:几点了?|几时了?|什么时间了?|报个?时|今天(?:是)?(?:几月几[号日]|几号|星期几|周几))$",
    flags=re.I,
)
_DIRECT_MUTE_RE = re.compile(r"^(?:把(?:电脑|系统)?(?:声音|音量))?(?:静音|闭麦|关掉声音|关闭声音)$")
_DIRECT_UNMUTE_RE = re.compile(r"^(?:取消静音|解除静音|恢复声音|打开声音)$")
_DIRECT_VOL_UP_RE = re.compile(
    r"^(?:(?:把)?(?:电脑|系统)?(?:声音|音量)(?:调大|放大|增大|加大|大一点|高一点|调高|提高|加一点)|大声一点)$"
)
_DIRECT_VOL_DOWN_RE = re.compile(
    r"^(?:(?:把)?(?:电脑|系统)?(?:声音|音量)(?:调小|放小|减小|降低|小一点|低一点|调低|减一点)|小声一点)$"
)
_DIRECT_VOL_SET_RE = re.compile(
    r"^(?:把)?(?:电脑|系统)?(?:声音|音量)(?:调到|设为|设置为|调成|放到|开到)\s*(\d{1,3})\s*%?$"
)
_DIRECT_VOL_GET_RE = re.compile(r"^(?:查看|看看|现在)?(?:电脑|系统)?(?:声音|音量)(?:是多少|多大)$")
# 按应用独立调节音量/静音快车道
_APP_VOL_NAME = r"([A-Za-z0-9\u4e00-\u9fa5·._\- ]{1,16}?)"
_DIRECT_APP_VOL_SET_RE = re.compile(
    rf"^(?:把|将)?{_APP_VOL_NAME}(?:的)?(?:声音|音量)(?:调到|设为|设置为|调成|放到|开到)\s*(\d{{1,3}})\s*%?$"
)
_DIRECT_APP_VOL_MUTE_RE = re.compile(
    rf"^(?:(?:把|将)?{_APP_VOL_NAME}(?:的)?(?:(?:声音|音量)?静音|(?:声音|音量)(?:关掉|关闭))|静音{_APP_VOL_NAME}(?:的)?(?:声音|音量)?|(?:关掉|关闭){_APP_VOL_NAME}(?:的)?(?:声音|音量))$"
)
_DIRECT_APP_VOL_UNMUTE_RE = re.compile(
    rf"^(?:(?:把|将)?{_APP_VOL_NAME}(?:的)?(?:声音|音量)?(?:取消静音|解除静音|恢复声音|打开声音)|(?:取消|解除)静音{_APP_VOL_NAME}|(?:取消|解除){_APP_VOL_NAME}(?:的)?静音|(?:恢复|打开){_APP_VOL_NAME}(?:的)?(?:声音|音量))$"
)
_DIRECT_APP_VOL_UP_RE = re.compile(
    rf"^(?:(?:把|将)?{_APP_VOL_NAME}(?:的)?(?:声音|音量)?(?:调大|放大|增大|加大|大一点|高一点|调高|提高|加一点|大声一点)|(?:调大|放大|增大|调高|提高){_APP_VOL_NAME}(?:的)?(?:声音|音量))$"
)
_DIRECT_APP_VOL_DOWN_RE = re.compile(
    rf"^(?:(?:把|将)?{_APP_VOL_NAME}(?:的)?(?:声音|音量)?(?:调小|放小|减小|降低|小一点|低一点|调低|减一点|小声一点)|(?:调小|放小|减小|调低|降低){_APP_VOL_NAME}(?:的)?(?:声音|音量))$"
)
_DIRECT_APP_VOL_GET_RE = re.compile(
    rf"^(?:(?:查看|看看){_APP_VOL_NAME}(?:的)?(?:声音|音量)(?:是多少|多大)?|(?:现在)?{_APP_VOL_NAME}(?:的)?(?:声音|音量)(?:是多少|多大))$"
)
_DIRECT_SYS_STATUS_RE = re.compile(
    r"^(?:查看|看看|查一下|检查|现在)?(?:电脑|系统|显卡|显存|gpu|cpu|内存|电量|电池)"
    r"(?:状态|占用|使用率|温度|还剩多少|是多少|情况|信息)?$",
    flags=re.I,
)
_DIRECT_OPEN_FOLDER_RE = re.compile(
    r"^(?:打开|进入)(桌面|下载|文档|图片|视频|音乐文件夹|[cdefgCDEFG]盘)(?:文件夹|目录)?$"
)
_DIRECT_SAFE_APPS: dict[str, str] = {
    "计算器": "计算器",
    "记事本": "记事本",
    "画图": "画图",
    "微信": "微信",
    "qq": "QQ",
    "qq音乐": "QQ音乐",
    "q音乐": "QQ音乐",
    "音乐": "QQ音乐",
    "网易云音乐": "网易云音乐",
    "网易云": "网易云音乐",
    "浏览器": "浏览器",
    "chrome": "Chrome",
    "edge": "Edge",
    "vscode": "VSCode",
    "vs code": "VSCode",
    "任务管理器": "任务管理器",
    "控制面板": "控制面板",
    "系统设置": "设置",
    "设置": "设置",
    "命令行": "命令行",
    "终端": "终端",
    "cmd": "命令行",
    "powershell": "PowerShell",
    "steam": "Steam",
    "钉钉": "钉钉",
    "飞书": "飞书",
    "wps": "WPS",
}
_DIRECT_OPEN_APP_RE = re.compile(r"^(打开|启动|运行|开一下|再开)\s*([A-Za-z0-9\u4e00-\u9fa5·._\- ]{1,16})$")
_DIRECT_OPEN_NON_APP_RE = re.compile(
    r"(网站|网址|网页|链接|官网|百度|知乎|b站|哔哩哔哩|淘宝|京东|github|新闻|天气|搜索|播放|放歌|听歌|刷歌|电脑|屏幕|显示器|文件夹|目录|桌面|下载|文档|图片|[cdefg]盘|声音|音量|麦克风|静音)",
    flags=re.I,
)
_DIRECT_ALIAS_LIST_RE = re.compile(r"^(?:查看|看看|列出|有哪些)?(?:我的)?(?:自定义)?(?:软件|应用)(?:别称|别名|简称|外号)(?:列表)?$")
_DIRECT_ALIAS_ADD_1_RE = re.compile(
    r"^(?:把|将)\s*([A-Za-z0-9\u4e00-\u9fa5·._\-]{1,14})\s*(?:设为|设置为|绑定到|绑定为|关联到|映射为)\s*(.+?)(?:的(?:别称|别名|简称|外号))?$"
)
_DIRECT_ALIAS_ADD_2_RE = re.compile(
    r"^(?:给|为)\s*(.+?)\s*(?:起个?|加个?|添加|设置|设个?)(?:别称|别名|简称|外号)(?:叫|为|是)?\s*([A-Za-z0-9\u4e00-\u9fa5·._\-]{1,14})$"
)
_DIRECT_ALIAS_DEL_RE = re.compile(
    r"^(?:删除|移除|取消)(?:软件|应用)?(?:别称|别名|简称|外号)?\s*([A-Za-z0-9\u4e00-\u9fa5·._\-]{1,14}?)(?:的(?:别称|别名|简称|外号))?$"
)
_DIRECT_TIMER_RE = re.compile(
    r"^(?:(?:设个?|定个?|设置)?\s*)?(\d{1,4})\s*(秒钟?|分钟?|分|小时|个小时)后\s*(?:提醒我?|叫我|闹钟)\s*(.*)$"
)
_DIRECT_NOTE_LIST_RE = re.compile(r"^(?:查看|看看|列出|读一下|念一下)?(?:我的)?(?:备忘录?|待办(?:事项)?)$")
_DIRECT_NOTE_ADD_RE = re.compile(r"^(?:记个?|记一下|添加|写个?|新增)(?:备忘录?|待办)[：:\s]*(.+)$")
_DIRECT_POWER_CANCEL_RE = re.compile(r"^(?:取消|撤销|停止|别|不要)(?:定时)?(?:关机|重启)$")
_DIRECT_POWER_SCREEN_OFF_RE = re.compile(
    r"^(?:(?:把)?(?:电脑)?(?:屏幕|显示器)(?:关掉|关闭|熄灭)|(?:关闭|关掉)(?:电脑)?(?:屏幕|显示器)|息屏|熄屏|关屏)$"
)
_DIRECT_POWER_LOCK_RE = re.compile(r"^(?:锁定?(?:电脑)?屏幕|锁屏|锁一下屏)$")
_DIRECT_POWER_SLEEP_RE = re.compile(r"^(?:让)?(?:电脑)?(?:进入)?(?:睡眠|休眠)(?:模式|状态)?$")
_DIRECT_POWER_RESTART_RE = re.compile(r"^(?:重启|重新启动)(?:电脑|系统)?$")
_DIRECT_POWER_SHUTDOWN_RE = re.compile(r"^(?:关闭电脑|电脑关机|关机|把电脑关了|关掉电脑)$")
_DIRECT_POWER_TIMED_SHUTDOWN_RE = re.compile(r"^(\d{1,4})\s*(秒钟?|分钟?|分|小时|个小时)后\s*(?:自动)?(?:关机|关闭电脑)$")


def decide_direct_local_action(user_text: str) -> tuple[str, dict[str, Any]] | None:
    """Tier-1 确定性本地高频指令快车道：对明确的时间、音量、状态、常用软件/文件夹、倒计时与备忘指令免经 LLM 毫秒级直达执行。"""
    raw = (user_text or "").strip()
    if not raw or len(raw) > 32:
        return None
    cleaned = _DIRECT_MUSIC_PREFIX_RE.sub("", raw).strip()
    cleaned = _DIRECT_MUSIC_SUFFIX_RE.sub("", cleaned).strip()
    if not cleaned:
        return None

    if _DIRECT_TIME_RE.fullmatch(cleaned):
        return ("get_current_time", {})
    if _DIRECT_MUTE_RE.fullmatch(cleaned):
        return ("control_volume", {"action": "mute"})
    if _DIRECT_UNMUTE_RE.fullmatch(cleaned):
        return ("control_volume", {"action": "unmute"})
    if _DIRECT_VOL_UP_RE.fullmatch(cleaned):
        return ("control_volume", {"action": "up"})
    if _DIRECT_VOL_DOWN_RE.fullmatch(cleaned):
        return ("control_volume", {"action": "down"})
    if _DIRECT_VOL_GET_RE.fullmatch(cleaned):
        return ("control_volume", {"action": "get"})
    m_vol = _DIRECT_VOL_SET_RE.fullmatch(cleaned)
    if m_vol:
        lvl = max(0, min(100, int(m_vol.group(1))))
        return ("control_volume", {"action": "set", "level": lvl})

    # 按应用独立音量/静音快车道（如“把QQ音乐音量调到30”、“把浏览器静音”、“调小终末地的声音”）
    m_av_set = _DIRECT_APP_VOL_SET_RE.fullmatch(cleaned)
    if m_av_set:
        app_n = m_av_set.group(1).strip()
        lvl = max(0, min(100, int(m_av_set.group(2))))
        if app_n and app_n not in ("电脑", "系统"):
            return ("control_volume", {"action": "set", "level": lvl, "app_name": app_n})
    m_av_unmute = _DIRECT_APP_VOL_UNMUTE_RE.fullmatch(cleaned)
    if m_av_unmute:
        app_n = (m_av_unmute.group(1) or m_av_unmute.group(2) or m_av_unmute.group(3) or m_av_unmute.group(4) or "").strip()
        if app_n and app_n not in ("电脑", "系统"):
            return ("control_volume", {"action": "unmute", "app_name": app_n})
    m_av_mute = _DIRECT_APP_VOL_MUTE_RE.fullmatch(cleaned)
    if m_av_mute:
        app_n = (m_av_mute.group(1) or m_av_mute.group(2) or m_av_mute.group(3) or "").strip()
        if app_n and app_n not in ("电脑", "系统"):
            return ("control_volume", {"action": "mute", "app_name": app_n})
    m_av_up = _DIRECT_APP_VOL_UP_RE.fullmatch(cleaned)
    if m_av_up:
        app_n = (m_av_up.group(1) or m_av_up.group(2) or "").strip()
        if app_n and app_n not in ("电脑", "系统"):
            return ("control_volume", {"action": "up", "app_name": app_n})
    m_av_down = _DIRECT_APP_VOL_DOWN_RE.fullmatch(cleaned)
    if m_av_down:
        app_n = (m_av_down.group(1) or m_av_down.group(2) or "").strip()
        if app_n and app_n not in ("电脑", "系统"):
            return ("control_volume", {"action": "down", "app_name": app_n})
    m_av_get = _DIRECT_APP_VOL_GET_RE.fullmatch(cleaned)
    if m_av_get:
        app_n = (m_av_get.group(1) or m_av_get.group(2) or "").strip()
        if app_n and app_n not in ("电脑", "系统"):
            return ("control_volume", {"action": "get", "app_name": app_n})
    if _DIRECT_SYS_STATUS_RE.fullmatch(cleaned):
        return ("get_system_status", {})

    m_folder = _DIRECT_OPEN_FOLDER_RE.fullmatch(cleaned)
    if m_folder:
        folder = m_folder.group(1).replace("文件夹", "")
        return ("open_folder", {"folder": folder})

    if _DIRECT_ALIAS_LIST_RE.fullmatch(cleaned):
        return ("manage_app_aliases", {"action": "list"})
    m_al1 = _DIRECT_ALIAS_ADD_1_RE.fullmatch(cleaned)
    if m_al1:
        al, tgt = m_al1.group(1).strip(), m_al1.group(2).strip()
        if al and tgt:
            return ("manage_app_aliases", {"action": "add", "alias": al, "target": tgt})
    m_al2 = _DIRECT_ALIAS_ADD_2_RE.fullmatch(cleaned)
    if m_al2:
        tgt, al = m_al2.group(1).strip(), m_al2.group(2).strip()
        if al and tgt:
            return ("manage_app_aliases", {"action": "add", "alias": al, "target": tgt})
    if any(kw in cleaned for kw in ("别称", "别名", "简称", "外号")):
        m_ald = _DIRECT_ALIAS_DEL_RE.fullmatch(cleaned)
        if m_ald and m_ald.group(1).strip():
            return ("manage_app_aliases", {"action": "delete", "alias": m_ald.group(1).strip()})

    m_app = _DIRECT_OPEN_APP_RE.fullmatch(cleaned)
    if m_app:
        verb = m_app.group(1).strip()
        raw_app = m_app.group(2).strip()
        app_key = raw_app.lower()
        # 1) 优先匹配用户自定义的软件别称/简称（毫秒级直达）
        if resolve_custom_app_alias(raw_app) is not None:
            return ("open_application", {"app_name": raw_app})
        # 2) 内置常见软件白名单
        canonical = _DIRECT_SAFE_APPS.get(app_key)
        if canonical:
            return ("open_application", {"app_name": canonical})
        # 2.5) 多软件同时打开（如“打开 N N 和终末地”、“启动微信、QQ和记事本”）
        multi_parts = split_multi_app_names(raw_app)
        if len(multi_parts) > 1 and not any(_DIRECT_OPEN_NON_APP_RE.search(p) for p in multi_parts):
            if (
                any(resolve_custom_app_alias(p) is not None or p.lower() in _DIRECT_SAFE_APPS for p in multi_parts)
                or verb in ("打开", "启动", "运行")
            ):
                return ("open_application", {"app_name": raw_app})
        # 3) 明确的“启动/运行 XX”或“打开 XX软件/应用”直达本地启动器
        if not _DIRECT_OPEN_NON_APP_RE.search(raw_app):
            stripped_app = re.sub(r"(?:软件|应用|程序)$", "", raw_app).strip()
            if stripped_app and (verb in ("启动", "运行") or raw_app.endswith(("软件", "应用", "程序"))):
                return ("open_application", {"app_name": stripped_app})

    m_timer = _DIRECT_TIMER_RE.fullmatch(cleaned)
    if m_timer:
        val = int(m_timer.group(1))
        unit = m_timer.group(2)
        msg = (m_timer.group(3) or "").strip("，,：: ") or "时间到了"
        if val > 0:
            mult = 3600 if "小时" in unit else (60 if "分" in unit else 1)
            return ("set_timer", {"seconds": val * mult, "message": msg})

    if _DIRECT_NOTE_LIST_RE.fullmatch(cleaned):
        return ("manage_notes", {"action": "list"})

    m_note = _DIRECT_NOTE_ADD_RE.fullmatch(cleaned)
    if m_note:
        content = m_note.group(1).strip()
        if content:
            return ("manage_notes", {"action": "add", "content": content})

    # 电源与屏幕控制快车道（高危操作仍会严格走语音/弹窗二次确认；取消关机直接执行）
    if _DIRECT_POWER_CANCEL_RE.fullmatch(cleaned):
        return ("system_power_action", {"action": "cancel_shutdown"})
    if _DIRECT_POWER_SCREEN_OFF_RE.fullmatch(cleaned):
        return ("system_power_action", {"action": "screen_off"})
    if _DIRECT_POWER_LOCK_RE.fullmatch(cleaned):
        return ("system_power_action", {"action": "lock"})
    if _DIRECT_POWER_SLEEP_RE.fullmatch(cleaned):
        return ("system_power_action", {"action": "sleep"})
    if _DIRECT_POWER_RESTART_RE.fullmatch(cleaned):
        return ("system_power_action", {"action": "restart"})
    if _DIRECT_POWER_SHUTDOWN_RE.fullmatch(cleaned):
        return ("system_power_action", {"action": "shutdown", "delay_seconds": 10})
    m_tshut = _DIRECT_POWER_TIMED_SHUTDOWN_RE.fullmatch(cleaned)
    if m_tshut:
        val = int(m_tshut.group(1))
        unit = m_tshut.group(2)
        if val > 0:
            mult = 3600 if "小时" in unit else (60 if "分" in unit else 1)
            return ("system_power_action", {"action": "shutdown", "delay_seconds": val * mult})
    return None

_WEB_UNCERTAINTY_OR_REFUSAL_RE = re.compile(
    r"(无法联网|不能联网|没有联网|无法访问互联网|无法获取实时|无法查询实时|不能实时查询|"
    r"知识库截止|训练数据截止|知识截止于|信息截止到|截至我的知识|"
    r"本地知识库里没有|没有准确信息|暂未查到准确信息|我不确定|"
    r"我没有关于.{1,15}的(最新|实时|确切|准确)信息|"
    r"建议您?(上网|联网|通过搜索引擎|查询官方)|我无法得知.{1,12}(最新|实时|当前))"
)

_FACT_SUSPECT_RE = re.compile(
    r"(是谁|是哪|在哪|哪里|哪年|哪一年|什么时候|多少|几岁|多大|身高|票房|冠军|价格|多少钱|演过|唱过|作品|是真的吗)"
)

_ACTION_INTENT_HINTS = (
    "打开",
    "再开",
    "开一下",
    "开音乐",
    "开q",
    "开s",
    "开微",
    "开网",
    "启动",
    "关闭",
    "关掉",
    "关了",
    "退出",
    "静音",
    "调大",
    "调小",
    "调高",
    "调低",
    "调音量",
    "设音量",
    "调声音",
    "显存",
    "显卡",
    "电量",
    "锁屏",
    "关屏",
    "睡眠",
    "关机",
    "备忘",
    "待办",
    "倒计时",
    "闹钟",
    "提醒我",
    "文件夹",
    "播放",
    "放一首",
    "放首",
    "放点",
    "放一下",
    "来一首",
    "来首",
    "来点",
    "我想听",
    "想听",
    "听一首",
    "听一下",
    "听点",
    "点歌",
    "放歌",
    "放音乐",
    "听歌",
    "听音乐",
    "刷歌",
    "随便听听",
    "随便放",
    "切歌",
    "下一首",
    "下一曲",
    "上一首",
    "上一曲",
    "暂停",
    "停止播放",
    "停一下",
    "继续播放",
    "恢复播放",
    "我喜欢",
    "红心",
    "收藏这首",
    "收藏当前",
)

_PLATFORM_TOOL_HINTS = (
    "antigravity",
    "反重力",
    "平台",
    "派发",
    "对话列表",
    "查询对话",
    "编程任务",
    "转交",
)

_LOCAL_TOOL_BROAD_HINTS = (
    "音量",
    "声音",
    "软件",
    "应用",
    "程序",
    "别称",
    "别名",
    "简称",
    "外号",
    "桌面",
    "c盘",
    "d盘",
    "e盘",
    "内存",
    "cpu",
    "电池",
    "电脑状态",
    "系统状态",
    "几点",
    "星期几",
    "几号",
    "周几",
    "提醒",
    "qq",
    "微信",
    "浏览器",
    "记事本",
    "计算器",
    "vscode",
    "音乐",
    "歌曲",
)

_WEB_TOOL_HINTS = (
    "天气",
    "气温",
    "几度",
    "下雨",
    "搜索",
    "搜一下",
    "查一下",
    "查下",
    "网页",
    "网站",
    "网址",
    "官网",
    "百度",
    "知乎",
    "b站",
    "bilibili",
    "github",
    "新闻",
    "热搜",
    "最新",
    "今年",
    "最近",
    "冠军",
    "股价",
    "金价",
    "多少钱",
)


def select_relevant_tool_categories(
    user_text: str,
    prior_history: list[dict[str, Any]],
    config: AppConfig,
    *,
    has_auto_web_result: bool = False,
) -> tuple[bool, bool, bool]:
    """按需裁剪每轮请求挂载的工具分类 (need_local, need_web, need_platform)，大幅减少小模型 Prompt Prefill 延迟。"""
    if has_auto_web_result:
        return (False, False, False)

    low = (user_text or "").lower()
    recent_had_tool = any(
        m.get("role") == "tool" or bool(m.get("tool_calls"))
        for m in prior_history[-4:]
    )

    need_platform = bool(getattr(config, "enable_antigravity_tools", True)) and any(
        k in low for k in _PLATFORM_TOOL_HINTS
    )
    need_local = bool(config.enable_local_tools) and (
        _has_action_intent(user_text)
        or any(k in low for k in _LOCAL_TOOL_BROAD_HINTS)
        or recent_had_tool
    )
    need_web = bool(config.enable_web_tools) and (
        any(k in low for k in _WEB_TOOL_HINTS) or bool(_FACT_SUSPECT_RE.search(user_text))
    )
    return (need_local, need_web, need_platform)


def _log_debug(msg: str) -> None:
    write_app_log("LLM", msg)


def _is_loopback_url(url: str) -> bool:
    """判断请求地址是否为本机回环地址（本机地址必须绕过系统代理/HTTP_PROXY，避免代理劫持报 WinError 10054 / HTTP 502）。"""
    try:
        host = (urllib.parse.urlparse(url).hostname or "").strip().lower()
        return host in ("127.0.0.1", "localhost", "::1")
    except Exception:
        return False


def _is_transient_conn_error(err: str | None) -> bool:
    """判断是否为可自动重连恢复的瞬时连接重置/网关抖动错误（如 WinError 10054、代理断开、本地引擎崩溃重启等）。"""
    if not err:
        return False
    low = err.lower()
    hints = (
        "10054",
        "10053",
        "10061",
        "远程主机强迫关闭",
        "connection reset",
        "connection aborted",
        "remoteprotocolerror",
        "server disconnected",
        "peer closed connection",
        "incomplete chunked read",
        "broken pipe",
        "eof occurred",
        "readerror",
        "connecterror",
        "connecttimeout",
        "http 502",
        "http 503",
        "http 504",
    )
    return any(h in low for h in hints)


def _build_date_and_honesty_header(enable_web: bool) -> str:
    now = datetime.datetime.now()
    today = now.strftime("%Y年%m月%d日")
    year = now.year
    if enable_web:
        web_rule = (
            f"你的离线训练记忆已经过时，且对具体明星资料、影视作品与实时信息容易产生幻觉！"
            f"凡是涉及「天气气温、明星艺人、公众人物、演员歌手、影视综作品、歌曲演唱会、今年({year}年)/最近/最新动态、赛事冠军、新闻热搜、价格行情、百科事实」等问题，"
            f"必须先通过 get_weather 或 search_web 联网查证（若系统已自动执行联网检索，请直接基于检索结果作答）。"
            "【反胡说铁律】：1) 只能陈述联网检索结果中明确提及的事实、作品、年份、人物关系与温度数据，严禁用旧记忆覆盖或凭空编造；"
            "2) 若检索结果未包含用户询问的具体细节，必须坦诚说“检索结果中没有提到这一细节”或“暂未查到确切信息”，绝不允许猜测脑补！"
        )
    else:
        web_rule = (
            f"当前未开启联网工具，你的离线记忆早于 {year} 年。"
            f"凡是询问实时天气、{year} 年或近期赛事冠军、最新新闻、实时价格，或你没有 100% 确凿把握的明星资料与作品细节，"
            "严禁拿旧记忆猜测或胡编乱造，必须直接坦诚说明当前处于离线状态或不确定，无法获知准确信息。"
        )
    return (
        f"\n\n【当前日期与反幻觉铁律】今天是 {today}。{web_rule}"
        "如果搜索结果里没有明确答案或你没有确切把握，严禁凭空编造，直接说没查到或不确定。"
    )


def _build_native_tool_addendum() -> str:
    return (
        "\n\n【重要系统能力与多轮执行铁律】你当前运行在用户的本地 Windows 电脑桌面端，已挂载真实本地电脑控制工具"
        "（open_application、close_application、play_music、control_volume、get_system_status、open_folder、manage_notes、set_timer 等）。\n"
        "1. 当用户要求打开/关闭软件、播放歌曲、调节音量或执行电脑操作时，绝不要说“作为AI我无法操作你的电脑”，必须直接调用对应工具函数。\n"
        "2. 即使对话历史中之前已经打开或关闭过同一个软件，只要用户再次要求打开/关闭/再打开一次，本次也必须重新真实调用对应工具函数，"
        "绝对禁止在不调用工具的情况下口头回复“已打开 / 已关闭 / 正在打开 / 正在播放”！\n"
        "3. 用户的默认音乐应用是“QQ音乐”：当用户仅说“打开QQ音乐 / 打开音乐 / 关闭音乐 / 关闭Q音乐”（不包含播放、放歌、听歌、刷歌等播放指令）时，将 app_name 设为 \"QQ音乐\" 调用 open_application 或 close_application。\n"
        "4. 当用户要求播放音乐（例如“播放音乐”、“放歌”、“听歌”、“打开QQ音乐播放音乐”、“刷歌”、“随便放点歌”）、播放指定歌曲或歌手的歌（例如“播放周杰伦的爱你没差”、“播放周杰伦的歌”、“播放宋冬野的全部歌曲”）或控制音乐（“暂停播放”、“继续播放”、“下一首”、“切歌”、“上一首”、“添加到我喜欢”、“收藏这首歌”）时，"
        "必须只调用 play_music 工具（不要同时调用 open_application）：\n"
        "   - 仅说“播放音乐 / 放歌 / 听歌 / 刷歌”且未指明歌手与歌名时，传 action=\"play\"、song=\"\"、artist=\"\"，系统会自动打开QQ音乐的“刷歌”功能并开始播放；\n"
        "   - 只指定歌手未指定具体歌名时，只传 artist 且 song 留空，系统会自动加载该歌手的全部歌曲连播；\n"
        "   - 说“添加到我喜欢 / 标记为我喜欢 / 收藏这首歌 / 点红心”时，传 action=\"like\"。"
    )


def _build_prompt_tool_protocol(tools_schema: list[dict[str, Any]]) -> str:
    lines = [
        "\n\n【本地电脑控制指令协议（已获得用户授权，可直接操作本机）】",
        "你当前运行在用户的 Windows 电脑本地，已经接入真实电脑控制执行器。",
        "当用户要求执行电脑操作或查询工具时，即使前面已经执行过，本次也必须重新输出指令行（绝不要口头假装已执行）：",
        "[[TOOL:工具名|JSON参数]]",
        "示例（默认音乐应用为 QQ音乐）：",
        '- 打开软件：[[TOOL:open_application|{"app_name":"QQ音乐"}]]',
        '- 关闭软件：[[TOOL:close_application|{"app_name":"QQ音乐"}]]',
        '- 播放音乐（自动进QQ音乐刷歌）：[[TOOL:play_music|{"action":"play","app_name":"QQ音乐"}]]',
        '- 播放指定歌曲：[[TOOL:play_music|{"song":"爱你没差","artist":"周杰伦","app_name":"QQ音乐"}]]',
        '- 播放歌手全部歌曲：[[TOOL:play_music|{"artist":"周杰伦","app_name":"QQ音乐"}]]',
        '- 切下一首歌：[[TOOL:play_music|{"action":"next"}]]',
        '- 添加到我喜欢：[[TOOL:play_music|{"action":"like"}]]',
        '- 设置音量：[[TOOL:control_volume|{"action":"set","level":30}]]',
        '- 调大音量：[[TOOL:control_volume|{"action":"up"}]]',
        '- 静音：[[TOOL:control_volume|{"action":"mute"}]]',
        '- 查显卡与状态：[[TOOL:get_system_status|{}]]',
        '- 查当前时间：[[TOOL:get_current_time|{}]]',
        "",
        "当前全部可用工具清单：",
    ]
    for item in tools_schema:
        fn = item.get("function", {})
        name = fn.get("name", "")
        desc = fn.get("description", "")
        props = fn.get("parameters", {}).get("properties", {})
        arg_desc = ", ".join(
            f"{k}({v.get('type', 'any')}{':' + '/'.join(v['enum']) if 'enum' in v else ''})"
            for k, v in props.items()
        )
        lines.append(f"- {name}({arg_desc})：{desc}")
    lines.append(
        "\n规则：1) 需要调用工具时只输出 [[TOOL:...]]，不要输出多余寒暄；2) 不需要调用工具时正常口语回答，绝不要输出 [[TOOL:...]]。"
    )
    return "\n".join(lines)


def _extract_prompt_tool_calls(text: str) -> tuple[str, list[dict[str, Any]]]:
    calls: list[dict[str, Any]] = []
    for idx, match in enumerate(_TOOL_TAG_RE.finditer(text)):
        t_name = match.group(1).strip()
        raw_json = match.group(2).strip()
        calls.append(
            {
                "id": f"ptool_{idx}_{t_name}",
                "type": "function",
                "function": {"name": t_name, "arguments": raw_json},
            }
        )
    cleaned = _TOOL_TAG_RE.sub("", text).strip()
    return cleaned, calls


def _has_action_intent(user_text: str) -> bool:
    u = user_text.lower()
    return any(k in u for k in _ACTION_INTENT_HINTS)


def _looks_like_tool_refusal(user_text: str, reply_text: str) -> bool:
    return _has_action_intent(user_text) and any(k in reply_text.lower() for k in _REFUSAL_HINTS)


def _looks_like_fake_action(user_text: str, reply_text: str) -> bool:
    return _has_action_intent(user_text) and bool(_FAKE_ACTION_RE.search(reply_text))


class LLMClient:
    """管理多轮对话上下文（保真保存工具调用记录）、HTTP 连接池复用与双模 Agent 工具调用。"""

    def __init__(
        self,
        config: AppConfig,
        server_manager: LlamaServerManager,
        tool_registry: ToolRegistry,
    ) -> None:
        self._config = config
        self._server = server_manager
        self._tools = tool_registry
        self._history: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._auto_prompt_fallback: bool = False
        self._http_lock = threading.Lock()
        self._http_clients: dict[bool, httpx.Client] = {}

    def _get_http_client(self, use_trust_env: bool) -> httpx.Client:
        """复用长连接 HTTP Client，避免每轮对话重新执行 TCP + TLS 握手（节省 150~400ms）。"""
        with self._http_lock:
            client = self._http_clients.get(use_trust_env)
            if client is None or client.is_closed:
                client = httpx.Client(
                    timeout=httpx.Timeout(25.0, read=120.0),
                    trust_env=use_trust_env,
                    limits=httpx.Limits(max_connections=8, max_keepalive_connections=4, keepalive_expiry=60.0),
                )
                self._http_clients[use_trust_env] = client
            return client

    def _reset_http_client(self, use_trust_env: bool) -> None:
        with self._http_lock:
            client = self._http_clients.pop(use_trust_env, None)
        if client is not None:
            try:
                client.close()
            except Exception:
                pass

    def close_http_clients(self) -> None:
        with self._http_lock:
            clients = list(self._http_clients.values())
            self._http_clients.clear()
        for c in clients:
            try:
                c.close()
            except Exception:
                pass

    def shutdown(self) -> None:
        self.close_http_clients()

    def update_config(self, config: AppConfig) -> None:
        if (
            config.llm_mode != self._config.llm_mode
            or config.api_base_url != self._config.api_base_url
            or config.api_model != self._config.api_model
            or config.llm_tool_call_mode != self._config.llm_tool_call_mode
        ):
            self._auto_prompt_fallback = False
            self.close_http_clients()
        self._config = config

    def clear_history(self) -> None:
        with self._lock:
            self._history.clear()

    def get_history(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._history)

    def set_history(self, messages: list[dict[str, Any]]) -> None:
        with self._lock:
            self._history = list(messages)

    def _trim_history(self) -> None:
        """按用户轮次与上下文窗口长度双重裁剪历史，折叠旧轮次长检索结果，防止超出 4096 tokens 报 HTTP 400。"""
        # 1) 过滤历史报错信息，并折叠上一轮之前的超长 tool 检索文本
        cleaned: list[dict[str, Any]] = []
        last_user_idx = max((i for i, m in enumerate(self._history) if m.get("role") == "user"), default=-1)
        for i, m in enumerate(self._history):
            role = m.get("role")
            content = str(m.get("content") or "")
            if role == "assistant" and content.strip().startswith("对话请求出错："):
                if cleaned and cleaned[-1].get("role") == "user":
                    cleaned.pop()
                continue
            if role == "tool" and i < last_user_idx and len(content) > 220:
                m = {**m, "content": content[:220] + "...(历史检索摘要已折叠)"}
            cleaned.append(m)
        self._history = cleaned

        # 2) 按最大轮次裁剪
        max_turns = max(2, self._config.max_history_turns)
        user_indices = [i for i, m in enumerate(self._history) if m.get("role") == "user"]
        if len(user_indices) > max_turns:
            cut_at = user_indices[-max_turns]
            self._history = self._history[cut_at:]

        # 3) 按上下文窗口字符预算裁剪（为 system prompt + 12 个工具 JSON Schema + 本轮生成预留充足空间）
        ctx_size = max(2048, int(getattr(self._config, "llm_ctx_size", 4096) or 4096))
        char_budget = max(1400, int((ctx_size - 2200) * 1.1))

        def _total_chars(msgs: list[dict[str, Any]]) -> int:
            return sum(len(str(x.get("content") or "")) + len(json.dumps(x.get("tool_calls") or [], ensure_ascii=False)) for x in msgs)

        while _total_chars(self._history) > char_budget:
            u_idx = [i for i, m in enumerate(self._history) if m.get("role") == "user"]
            if len(u_idx) <= 1:
                break
            self._history = self._history[u_idx[1] :]

    def _resolve_endpoint(self) -> tuple[str, dict[str, str], str]:
        if self._config.llm_mode == "openai_api":
            base = self._config.api_base_url.strip().rstrip("/")
            url = base if base.endswith("/chat/completions") else f"{base}/chat/completions"
            headers = {"Content-Type": "application/json"}
            if self._config.api_key.strip():
                headers["Authorization"] = f"Bearer {self._config.api_key.strip()}"
            return url, headers, self._config.api_model.strip() or "deepseek-chat"

        return (
            f"{self._server.base_url}/chat/completions",
            {"Content-Type": "application/json"},
            self._config.llm_model_file,
        )

    def _should_use_prompt_protocol(self) -> bool:
        mode = (self._config.llm_tool_call_mode or "auto").lower()
        if mode == "prompt":
            return True
        if mode == "native":
            return False
        return self._config.llm_mode == "openai_api" and self._auto_prompt_fallback

    def chat_stream(
        self,
        user_text: str,
        *,
        cancel_event: threading.Event | None = None,
        on_token: Callable[[str], None] | None = None,
        on_tool_call: Callable[[str, dict[str, Any]], None] | None = None,
        on_tool_result: Callable[[str, str], None] | None = None,
        confirm_callback: ConfirmCallback | None = None,
    ) -> str:
        """执行一次完整的流式对话（保留完整工具调用历史，杜绝多轮假动作幻觉）。"""
        # Tier-1 确定性本地高频快车道（音乐播控 + 时间/音量）：免经过大模型直达工具，毫秒级响应
        if self._config.enable_local_tools and not (cancel_event and cancel_event.is_set()):
            direct_call: tuple[str, dict[str, Any]] | None = None
            if self._tools.get("play_music") is not None:
                direct_call = decide_direct_music_action(user_text)
            if direct_call is None and getattr(self._config, "enable_fast_local_commands", True):
                cand = decide_direct_local_action(user_text)
                if cand is not None and self._tools.get(cand[0]) is not None:
                    direct_call = cand

            if direct_call is not None:
                t_name, t_args = direct_call
                _log_debug(f"DIRECT_FASTPATH user={user_text!r} -> {t_name}({t_args})")
                if on_tool_call:
                    on_tool_call(t_name, t_args)
                tool_output = self._tools.execute(
                    t_name,
                    t_args,
                    confirm_dangerous=self._config.confirm_dangerous_tools,
                    confirm_callback=confirm_callback,
                )
                _log_debug(f"DIRECT_FASTPATH_RESULT {t_name}({t_args}) -> {tool_output}")
                if on_tool_result:
                    on_tool_result(t_name, tool_output)
                if on_token and tool_output:
                    on_token(tool_output)
                call_id = f"direct_{t_name}_0"
                with self._lock:
                    self._history.append({"role": "user", "content": user_text})
                    self._history.append(
                        {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": call_id,
                                    "type": "function",
                                    "function": {
                                        "name": t_name,
                                        "arguments": json.dumps(t_args, ensure_ascii=False),
                                    },
                                }
                            ],
                        }
                    )
                    self._history.append(
                        {"role": "tool", "tool_call_id": call_id, "content": tool_output}
                    )
                    self._history.append({"role": "assistant", "content": tool_output})
                    self._trim_history()
                return tool_output

        if self._config.llm_mode == "local":
            if not self._server.ensure_running():
                err = "本地大模型启动失败，请检查模型文件或显卡状态。"
                if on_token:
                    on_token(err)
                return err

        full_tools_schema = self._tools.get_openai_schemas(
            enable_local=self._config.enable_local_tools,
            enable_web=self._config.enable_web_tools,
            enable_platform=getattr(self._config, "enable_antigravity_tools", True),
        )
        use_prompt_mode = bool(full_tools_schema) and self._should_use_prompt_protocol()

        with self._lock:
            self._history.append({"role": "user", "content": user_text})
            self._trim_history()
            history_snapshot = list(self._history)

        reply, turn_records = self._execute_conversation(
            user_text=user_text,
            history_snapshot=history_snapshot,
            tools_schema=full_tools_schema,
            use_prompt_mode=use_prompt_mode,
            cancel_event=cancel_event,
            on_token=on_token,
            on_tool_call=on_tool_call,
            on_tool_result=on_tool_result,
            confirm_callback=confirm_callback,
        )

        if turn_records:
            with self._lock:
                self._history.extend(turn_records)
                self._trim_history()
        elif reply and not reply.startswith("对话请求出错："):
            with self._lock:
                self._history.append({"role": "assistant", "content": reply})
                self._trim_history()
        elif reply.startswith("对话请求出错："):
            with self._lock:
                if self._history and self._history[-1].get("role") == "user":
                    self._history.pop()
        return reply

    def _sanitize_history_for_mode(
        self, history: list[dict[str, Any]], use_prompt_mode: bool
    ) -> list[dict[str, Any]]:
        """在兼容指令模式下过滤掉原生 tool/tool_calls 结构，避免不支持原生 tools 的 API 报 400。"""
        if not use_prompt_mode:
            return list(history)
        cleaned: list[dict[str, Any]] = []
        for m in history:
            role = m.get("role")
            if role == "tool":
                continue
            if role == "assistant" and m.get("tool_calls") and not m.get("content"):
                continue
            if role in ("user", "assistant"):
                cleaned.append({"role": role, "content": m.get("content") or ""})
        return cleaned

    def _execute_conversation(
        self,
        *,
        user_text: str,
        history_snapshot: list[dict[str, Any]],
        tools_schema: list[dict[str, Any]],
        use_prompt_mode: bool,
        cancel_event: threading.Event | None,
        on_token: Callable[[str], None] | None,
        on_tool_call: Callable[[str, dict[str, Any]], None] | None,
        on_tool_result: Callable[[str, str], None] | None,
        confirm_callback: ConfirmCallback | None,
    ) -> tuple[str, list[dict[str, Any]]]:
        url, headers, model_name = self._resolve_endpoint()
        date_header = _build_date_and_honesty_header(self._config.enable_web_tools)
        full_tools_schema = list(tools_schema)

        prior_history = history_snapshot[:-1] if len(history_snapshot) > 1 else []
        executed_in_turn: set[tuple[str, str]] = set()
        auto_web_decision: WebIntentDecision | None = None
        auto_web_output: str | None = None

        if getattr(self._config, "auto_web_search", True):
            auto_web_decision = decide_web_action(user_text, prior_history)

        if (
            auto_web_decision is not None
            and self._config.enable_web_tools
            and self._tools.get(auto_web_decision.tool_name) is not None
            and not (cancel_event and cancel_event.is_set())
        ):
            t_name = auto_web_decision.tool_name
            t_args = auto_web_decision.tool_args
            call_sig = (t_name, json.dumps(t_args, sort_keys=True, ensure_ascii=False))
            executed_in_turn.add(call_sig)
            _log_debug(
                f"AUTO_WEB_JUDGE hit: category={auto_web_decision.category} "
                f"tool={t_name} args={t_args} reason={auto_web_decision.reason}"
            )
            if on_tool_call:
                on_tool_call(t_name, t_args)
            auto_web_output = self._tools.execute(
                t_name,
                t_args,
                confirm_dangerous=self._config.confirm_dangerous_tools,
                confirm_callback=confirm_callback,
            )
            _log_debug(f"AUTO_WEB_RESULT {t_name}({t_args}) -> {auto_web_output[:200]}")
            if on_tool_result:
                on_tool_result(t_name, auto_web_output)

        # 动态按需挂载工具 Schema：
        # 1) 已拿到前置联网检索结果时，仅保留被调用的那 1 个工具定义（兼容 OpenAI/llama.cpp tool 消息格式同时削减 92% Schema Token）
        # 2) 纯闲聊/普通问答不塞 17 个工具 Schema，首字响应速度提升 50%~80%
        if auto_web_decision is not None and auto_web_output is not None:
            active_tools_schema = [
                s
                for s in full_tools_schema
                if (s.get("function") or {}).get("name") == auto_web_decision.tool_name
            ]
        else:
            need_local, need_web, need_platform = select_relevant_tool_categories(
                user_text,
                prior_history,
                self._config,
                has_auto_web_result=False,
            )
            active_tools_schema = self._tools.get_openai_schemas(
                enable_local=need_local,
                enable_web=need_web,
                enable_platform=need_platform,
            )
        tools_schema = active_tools_schema
        if not tools_schema:
            use_prompt_mode = False

        def build_system_prompt(prompt_mode: bool) -> str:
            base = self._config.effective_system_prompt + date_header
            if not tools_schema:
                return base
            if prompt_mode:
                return base + _build_prompt_tool_protocol(tools_schema)
            return base + _build_native_tool_addendum()

        def build_initial_messages(prompt_mode: bool) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
            strip_tool_history = prompt_mode or (not tools_schema)
            msgs: list[dict[str, Any]] = [
                {"role": "system", "content": build_system_prompt(prompt_mode)},
                *self._sanitize_history_for_mode(history_snapshot, strip_tool_history),
            ]
            records: list[dict[str, Any]] = []
            if auto_web_decision is not None and auto_web_output is not None:
                if not prompt_mode:
                    call_id = f"auto_{auto_web_decision.tool_name}_0"
                    tc_item = {
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": auto_web_decision.tool_name,
                            "arguments": json.dumps(auto_web_decision.tool_args, ensure_ascii=False),
                        },
                    }
                    asst_msg: dict[str, Any] = {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [tc_item],
                    }
                    tool_msg: dict[str, Any] = {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "content": auto_web_output,
                    }
                    msgs.append(asst_msg)
                    msgs.append(tool_msg)
                    records.append(asst_msg)
                    records.append(tool_msg)
                else:
                    msgs.append(
                        {
                            "role": "assistant",
                            "content": f"正在为你联网查证：{auto_web_decision.reason}",
                        }
                    )
                    msgs.append(
                        {
                            "role": "user",
                            "content": (
                                f"工具 {auto_web_decision.tool_name} 执行结果：{auto_web_output}\n"
                                "请严格根据上述真实联网检索结果，用简洁自然的中文口语直接回复用户（严禁编造结果中未提及的事实，也不要再输出 [[TOOL:...]]）。"
                            ),
                        }
                    )
            elif auto_web_decision is not None and not self._config.enable_web_tools:
                if msgs and msgs[-1].get("role") == "user":
                    msgs[-1] = {
                        "role": "user",
                        "content": (
                            f"{msgs[-1].get('content', '')}\n"
                            f"（系统提示：{auto_web_decision.reason}，但当前未开启联网工具。对于实时天气、近期动态或你不确定的明星资料/作品细节，请直接坦诚告知用户当前处于离线状态无法查证，绝不要靠猜测胡说！）"
                        ),
                    }
            return msgs, records

        working_messages, turn_records = build_initial_messages(use_prompt_mode)
        final_reply_parts: list[str] = []
        force_tool_next = False
        retried_fake_action = False
        retried_web_uncertainty = False
        retried_empty_reply = False
        last_tool_output: str = auto_web_output or ""
        action_intent = bool(tools_schema) and _has_action_intent(user_text) and auto_web_output is None
        web_fallback_guard = (
            auto_web_output is None
            and self._config.enable_web_tools
            and getattr(self._config, "auto_web_search", True)
            and not action_intent
            and bool(_FACT_SUSPECT_RE.search(user_text))
        )

        for step in range(5):
            if cancel_event and cancel_event.is_set():
                break

            effective_temp = (
                min(float(self._config.llm_temperature), 0.35)
                if self._config.llm_mode == "local"
                else float(self._config.llm_temperature)
            )
            payload: dict[str, Any] = {
                "model": model_name,
                "messages": working_messages,
                "temperature": effective_temp,
                "max_tokens": self._config.llm_max_tokens,
                "stream": True,
            }
            if self._config.llm_mode == "local":
                payload["top_p"] = 0.8
                payload["top_k"] = 20
                payload["repeat_penalty"] = 1.08
                payload["cache_prompt"] = True
                payload["chat_template_kwargs"] = {
                    "enable_thinking": bool(self._config.llm_enable_thinking)
                }

            if tools_schema and not use_prompt_mode:
                payload["tools"] = tools_schema
                payload["tool_choice"] = "required" if force_tool_next else "auto"

            # 动作意图首轮或兼容模式下全段缓冲（防止把“假装已打开”或 [[TOOL:...]] 读出）；
            # 疑似事实核查首轮采用 14 字短前缀安全窗流式放行（确认非拒答/非“我不确定”后立即流式吐字给 TTS）
            full_buffer_text = (
                (use_prompt_mode and bool(tools_schema) and auto_web_output is None)
                or (action_intent and step == 0 and not retried_fake_action)
            )
            prefix_guard_mode = (
                (not full_buffer_text)
                and web_fallback_guard
                and step == 0
                and not retried_web_uncertainty
            )
            streamed_live = False
            prefix_buf: list[str] = []

            def _guarded_token_cb(tok: str) -> None:
                nonlocal streamed_live
                if streamed_live:
                    if on_token:
                        on_token(tok)
                    return
                prefix_buf.append(tok)
                joined = "".join(prefix_buf)
                # 若前 14 字内（或首个自然标点前）未触发不确定/拒答线索，立即放行进入全实时流式播报
                if len(joined) >= 14 or any(p in joined for p in ("，", ",", "。", "！", "!", "？", "?")):
                    if _WEB_UNCERTAINTY_OR_REFUSAL_RE.search(joined) or any(
                        cue in joined
                        for cue in ("无法", "不能联网", "知识库", "我不确定", "暂未查到", "截至我的", "抱歉", "没有关于")
                    ):
                        return
                    streamed_live = True
                    if on_token:
                        on_token(joined)
                    prefix_buf.clear()

            effective_on_token = (
                None
                if full_buffer_text
                else (_guarded_token_cb if prefix_guard_mode else on_token)
            )

            _log_debug(
                f"REQ mode={self._config.llm_mode} proto={'prompt' if use_prompt_mode else 'native'} "
                f"choice={payload.get('tool_choice', 'none')} url={url} model={model_name} "
                f"msgs={len(working_messages)} step={step}"
            )

            max_conn_attempts = 2 if self._config.llm_mode == "local" else 3
            step_text, reasoning_text, tool_calls, http_error = "", "", [], None
            for attempt in range(max_conn_attempts):
                if cancel_event and cancel_event.is_set():
                    break
                prefix_buf.clear()
                streamed_live = False
                guard = (
                    self._server.request_guard()
                    if self._config.llm_mode == "local"
                    else contextlib.nullcontext()
                )
                with guard:
                    step_text, reasoning_text, tool_calls, http_error = self._stream_once(
                        url=url,
                        headers=headers,
                        payload=payload,
                        cancel_event=cancel_event,
                        on_token=effective_on_token,
                    )
                if not http_error or (cancel_event and cancel_event.is_set()):
                    break
                _log_debug(
                    f"HTTP_ERROR step={step} attempt={attempt + 1}/{max_conn_attempts} "
                    f"mode={self._config.llm_mode} err={http_error}"
                )
                already_streamed = (
                    (bool(step_text) and not full_buffer_text and not prefix_guard_mode)
                    or streamed_live
                )
                if already_streamed or not _is_transient_conn_error(http_error) or attempt + 1 >= max_conn_attempts:
                    break
                self._reset_http_client(not _is_loopback_url(url))
                if self._config.llm_mode == "local":
                    _log_debug("Local llama-server connection reset; restarting engine and retrying once...")
                    if not self._server.ensure_running(force_restart=True):
                        break
                else:
                    time.sleep(0.5 * (attempt + 1))

            force_tool_next = False

            if cancel_event and cancel_event.is_set():
                if step_text:
                    final_reply_parts.append(step_text)
                break

            # 自动降级 0：上下文超出模型窗口 (HTTP 400 exceed_context_size_error) -> 自动清空历史仅保留当前回合重试
            if http_error and any(
                k in http_error.lower()
                for k in ("exceed_context_size", "exceeds the available context size", "context_length_exceeded", "maximum context length")
            ):
                _log_debug(f"Context overflow detected ({http_error[:120]}), trimming history to current turn and retrying.")
                history_snapshot = [{"role": "user", "content": user_text}]
                with self._lock:
                    self._history = list(history_snapshot)
                working_messages, turn_records = build_initial_messages(use_prompt_mode)
                continue

            # 自动降级 1：云端 API 返回 HTTP 4xx 拒绝 tools/tool_choice -> 切兼容指令模式重试（仅限 4xx，不误伤网络抖动）
            if (
                http_error
                and http_error.startswith("HTTP 4")
                and not use_prompt_mode
                and tools_schema
                and self._config.llm_mode == "openai_api"
                and (self._config.llm_tool_call_mode or "auto") == "auto"
            ):
                _log_debug(f"Native tools HTTP error ({http_error}), switching to prompt protocol.")
                self._auto_prompt_fallback = True
                use_prompt_mode = True
                working_messages, turn_records = build_initial_messages(True)
                continue

            if http_error:
                err_msg = f"对话请求出错：{http_error}"
                if on_token:
                    on_token(err_msg)
                return err_msg, []

            # 文本里直接包含 [[TOOL:...]] 时无条件解析执行
            if not tool_calls and "[[TOOL:" in step_text:
                cleaned_text, parsed_prompt_calls = _extract_prompt_tool_calls(step_text)
                if parsed_prompt_calls:
                    tool_calls = parsed_prompt_calls
                    step_text = cleaned_text

            # 联网兜底拦截：当模型在开启联网时没有调用搜索，却回复“无法联网/知识库截止/我不确定”时，自动触发 search_web 查证
            if (
                not tool_calls
                and not executed_in_turn
                and not streamed_live
                and step == 0
                and auto_web_output is None
                and not retried_web_uncertainty
                and self._config.enable_web_tools
                and getattr(self._config, "auto_web_search", True)
                and not action_intent
                and self._tools.get("search_web") is not None
                and _WEB_UNCERTAINTY_OR_REFUSAL_RE.search(step_text)
            ):
                retried_web_uncertainty = True
                fallback_q = _build_effective_search_query(user_text, prior_history)
                _log_debug(
                    f"INTERCEPTED uncertainty/cutoff reply ({step_text[:60]}), auto-triggering search_web({fallback_q})"
                )
                tool_calls = [
                    {
                        "id": "auto_search_fallback",
                        "type": "function",
                        "function": {
                            "name": "search_web",
                            "arguments": json.dumps({"query": fallback_q}, ensure_ascii=False),
                        },
                    }
                ]
                step_text = ""

            # 假动作 / 拒绝调用拦截：仅在当前回合尚未执行过任何工具 (step == 0 and not executed_in_turn) 时拦截！
            # 若此前按需裁剪未挂载全量工具但模型拒答，自动恢复 full_tools_schema 重试，确保零漏判。
            if (
                not tool_calls
                and not executed_in_turn
                and step == 0
                and full_tools_schema
                and not retried_fake_action
                and (
                    _looks_like_tool_refusal(user_text, step_text)
                    or _looks_like_fake_action(user_text, step_text)
                )
            ):
                retried_fake_action = True
                if len(tools_schema) < len(full_tools_schema):
                    tools_schema = full_tools_schema
                    use_prompt_mode = self._should_use_prompt_protocol()
                _log_debug(f"INTERCEPTED fake/refused action without tool_calls: {step_text[:80]}")
                if (
                    not use_prompt_mode
                    and self._config.llm_mode == "openai_api"
                    and (self._config.llm_tool_call_mode or "auto") == "auto"
                ):
                    # 云端 API 忽略了原生 tools -> 立刻切兼容指令协议重跑
                    self._auto_prompt_fallback = True
                    use_prompt_mode = True
                    working_messages = [
                        {"role": "system", "content": build_system_prompt(True)},
                        *self._sanitize_history_for_mode(history_snapshot, True),
                    ]
                    continue
                if not use_prompt_mode:
                    # 剥离旧历史干扰，直接用干净上下文 + tool_choice="required" 强制触发真实工具调用
                    force_tool_next = True
                    working_messages = [
                        {"role": "system", "content": build_system_prompt(False)},
                        {
                            "role": "user",
                            "content": f"{user_text}\n（系统提示：请立刻调用真实的电脑工具函数来执行，不要只口头回复）",
                        },
                    ]
                    continue

            if tool_calls:
                # 智能点歌升级与去重：
                # 1) 若用户说“打开QQ音乐播放周杰伦的爱你没差”，但模型只调了 open_application("QQ音乐")，自动升级为 play_music
                # 2) 若模型同时调了 open_application("QQ音乐") 和 play_music，自动剔除冗余的 open_application 防止双进程启动冲突
                tc_names = [str((tc.get("function") or {}).get("name", "")).strip() for tc in tool_calls]
                if "play_music" in tc_names and "open_application" in tc_names:
                    tool_calls = [
                        tc for tc in tool_calls if str((tc.get("function") or {}).get("name", "")).strip() != "open_application"
                    ]
                elif "open_application" in tc_names and "play_music" not in tc_names and self._tools.get("play_music") is not None:
                    u_stripped = user_text.strip()
                    m_song = _EXTRACT_SONG_PLAY_RE.search(u_stripped)
                    raw_song_part = m_song.group(1).strip("。！？!?，, ") if m_song else ""
                    is_general_music_cmd = bool(_GENERAL_MUSIC_PLAY_RE.search(u_stripped))
                    if raw_song_part or is_general_music_cmd:
                        for tc in tool_calls:
                            fn = tc.get("function") or {}
                            if fn.get("name") == "open_application":
                                try:
                                    old_args = json.loads(fn.get("arguments") or "{}") if isinstance(fn.get("arguments"), str) else (fn.get("arguments") or {})
                                except Exception:
                                    old_args = {}
                                app_arg = str(old_args.get("app_name") or "QQ音乐")
                                if "".join(app_arg.lower().split()) not in ("qq音乐", "q音乐", "音乐", "网易云音乐", "网易云", "cloudmusic"):
                                    continue
                                target_song = (
                                    ""
                                    if raw_song_part.lower() in ("", "音乐", "歌", "歌曲", "qq音乐", "q音乐", "网易云音乐", "刷歌", "刷歌模式")
                                    else raw_song_part
                                )
                                fn["name"] = "play_music"
                                fn["arguments"] = json.dumps(
                                    {"song": target_song, "app_name": app_arg, "action": "play"},
                                    ensure_ascii=False,
                                )
                                _log_debug(f"UPGRADED open_application -> play_music(song={target_song!r}, app_name={app_arg!r})")
                                break

                _log_debug(
                    f"TOOL_CALLS count={len(tool_calls)} names={[tc['function']['name'] for tc in tool_calls]}"
                )
                if not use_prompt_mode:
                    assistant_msg: dict[str, Any] = {
                        "role": "assistant",
                        "content": step_text if step_text else None,
                        "tool_calls": tool_calls,
                    }
                    if reasoning_text:
                        assistant_msg["reasoning_content"] = reasoning_text
                    working_messages.append(assistant_msg)
                    turn_records.append(assistant_msg)
                else:
                    working_messages.append(
                        {"role": "assistant", "content": step_text or "正在为你执行本地电脑工具..."}
                    )

                tool_summary_lines: list[str] = []
                for tc in tool_calls:
                    fn = tc.get("function", {})
                    t_name = str(fn.get("name", "")).strip()
                    raw_args = fn.get("arguments", "{}")
                    try:
                        parsed_args = (
                            json.loads(raw_args)
                            if isinstance(raw_args, str) and raw_args.strip()
                            else (raw_args if isinstance(raw_args, dict) else {})
                        )
                    except json.JSONDecodeError:
                        parsed_args = {}

                    call_sig = (t_name, json.dumps(parsed_args, sort_keys=True, ensure_ascii=False))
                    if call_sig in executed_in_turn:
                        tool_output = "该工具在当前回合刚刚已执行成功，请不要重复调用，直接用简洁中文向用户汇报结果即可。"
                    else:
                        executed_in_turn.add(call_sig)
                        if on_tool_call:
                            on_tool_call(t_name, parsed_args)

                        tool_output = self._tools.execute(
                            t_name,
                            parsed_args,
                            confirm_dangerous=self._config.confirm_dangerous_tools,
                            confirm_callback=confirm_callback,
                        )
                        last_tool_output = tool_output
                        _log_debug(f"TOOL_RESULT {t_name}({parsed_args}) -> {tool_output[:200]}")

                        if on_tool_result:
                            on_tool_result(t_name, tool_output)

                    if not use_prompt_mode:
                        tool_msg = {
                            "role": "tool",
                            "tool_call_id": tc.get("id") or f"call_{t_name}",
                            "content": tool_output,
                        }
                        working_messages.append(tool_msg)
                        turn_records.append(tool_msg)
                    else:
                        tool_summary_lines.append(f"工具 {t_name} 执行结果：{tool_output}")

                if use_prompt_mode:
                    working_messages.append(
                        {
                            "role": "user",
                            "content": (
                                "\n".join(tool_summary_lines)
                                + "\n请根据上述工具真实执行结果，用简洁自然的中文口语直接回复用户（不要再输出 [[TOOL:...]]）。"
                            ),
                        }
                    )
                continue

            # 空回复自动恢复：小模型（如 Qwen3-0.6B）在挂载工具或总结工具结果时偶发只输出空 <think> 后直接结束，
            # 绝不静默返回空字符串导致用户“说完话无反应”
            if not step_text.strip():
                if last_tool_output.strip():
                    # 本回合已实际执行过工具，直接汇报工具执行结果
                    fallback_reply = last_tool_output.strip().splitlines()[0][:180]
                    _log_debug(f"EMPTY_REPLY_FALLBACK_TOOL -> {fallback_reply}")
                    if on_token:
                        on_token(fallback_reply)
                    final_reply_parts.append(fallback_reply)
                    turn_records.append({"role": "assistant", "content": fallback_reply})
                    break
                if not retried_empty_reply and not (cancel_event and cancel_event.is_set()):
                    retried_empty_reply = True
                    _log_debug(f"EMPTY_REPLY_RETRY step={step} tools={len(tools_schema)} -> retrying cleanly")
                    tools_schema = []
                    use_prompt_mode = False
                    working_messages = [
                        {"role": "system", "content": self._config.effective_system_prompt + date_header},
                        {"role": "user", "content": user_text},
                    ]
                    continue
                fallback_reply = "抱歉，刚才没反应过来，你可以再说一遍吗？"
                _log_debug("EMPTY_REPLY_FINAL_FALLBACK")
                if on_token:
                    on_token(fallback_reply)
                final_reply_parts.append(fallback_reply)
                turn_records.append({"role": "assistant", "content": fallback_reply})
                break

            # 本轮无工具调用，若前面做了缓冲（或前缀缓冲未触发实时放行）则把合法文本正常吐出给界面和 TTS
            if full_buffer_text and step_text and on_token:
                on_token(step_text)
            elif prefix_guard_mode and not streamed_live and prefix_buf and on_token:
                on_token("".join(prefix_buf))
                prefix_buf.clear()
            if step_text:
                final_reply_parts.append(step_text)
                turn_records.append({"role": "assistant", "content": step_text})
            break

        return "".join(final_reply_parts).strip(), turn_records

    def _stream_once(
        self,
        *,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
        cancel_event: threading.Event | None,
        on_token: Callable[[str], None] | None,
    ) -> tuple[str, str, list[dict[str, Any]], str | None]:
        content_chunks: list[str] = []
        reasoning_chunks: list[str] = []
        tool_calls_map: dict[int, dict[str, Any]] = {}
        in_think_tag = False
        pending_buf = ""

        use_trust_env = not _is_loopback_url(url)
        try:
            client = self._get_http_client(use_trust_env)
            with client.stream("POST", url, headers=headers, json=payload) as resp:
                    if resp.status_code >= 400:
                        body = resp.read().decode("utf-8", errors="ignore")[:400]
                        return "", "", [], f"HTTP {resp.status_code}: {body}"

                    for raw_line in resp.iter_lines():
                        if cancel_event and cancel_event.is_set():
                            break
                        if not raw_line:
                            continue
                        line = raw_line.strip()
                        if not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if data_str == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue

                        choices = chunk.get("choices") or []
                        if not choices:
                            continue
                        delta = choices[0].get("delta") or choices[0].get("message") or {}

                        r_piece = delta.get("reasoning_content")
                        if r_piece:
                            reasoning_chunks.append(r_piece)

                        text_piece = delta.get("content")
                        if text_piece:
                            pending_buf += text_piece
                            while pending_buf:
                                if in_think_tag:
                                    end_idx = pending_buf.find("</think>")
                                    if end_idx != -1:
                                        pending_buf = pending_buf[end_idx + 8 :]
                                        in_think_tag = False
                                    else:
                                        if len(pending_buf) > 16:
                                            pending_buf = pending_buf[-16:]
                                        break
                                else:
                                    start_idx = pending_buf.find("<think>")
                                    if start_idx != -1:
                                        before = pending_buf[:start_idx]
                                        if before:
                                            content_chunks.append(before)
                                            if on_token:
                                                on_token(before)
                                        pending_buf = pending_buf[start_idx + 7 :]
                                        in_think_tag = True
                                    elif "<" in pending_buf and len(pending_buf) - pending_buf.rfind("<") < 7:
                                        cut = pending_buf.rfind("<")
                                        safe = pending_buf[:cut]
                                        if safe:
                                            content_chunks.append(safe)
                                            if on_token:
                                                on_token(safe)
                                        pending_buf = pending_buf[cut:]
                                        break
                                    else:
                                        content_chunks.append(pending_buf)
                                        if on_token:
                                            on_token(pending_buf)
                                        pending_buf = ""
                                        break

                        for pos, tc_delta in enumerate(delta.get("tool_calls") or []):
                            raw_idx = tc_delta.get("index")
                            idx = int(raw_idx) if raw_idx is not None else pos
                            entry = tool_calls_map.setdefault(
                                idx,
                                {
                                    "id": tc_delta.get("id") or f"call_{idx}",
                                    "type": "function",
                                    "function": {"name": "", "arguments": ""},
                                },
                            )
                            if tc_delta.get("id"):
                                entry["id"] = tc_delta["id"]
                            fn_delta = tc_delta.get("function") or {}
                            name_part = fn_delta.get("name")
                            if name_part:
                                cur_name = entry["function"]["name"]
                                if not cur_name:
                                    entry["function"]["name"] = name_part
                                elif cur_name != name_part and self._tools.get(cur_name) is None:
                                    entry["function"]["name"] = cur_name + name_part
                            args_part = fn_delta.get("arguments")
                            if args_part:
                                if isinstance(args_part, dict):
                                    entry["function"]["arguments"] = json.dumps(args_part, ensure_ascii=False)
                                else:
                                    entry["function"]["arguments"] += str(args_part)

            if pending_buf and not in_think_tag:
                content_chunks.append(pending_buf)
                if on_token:
                    on_token(pending_buf)

        except Exception as e:
            return "", "", [], (str(e) or type(e).__name__)

        tool_calls = [tool_calls_map[k] for k in sorted(tool_calls_map.keys())]
        return "".join(content_chunks), "".join(reasoning_chunks), tool_calls, None


def diagnose_api_tool_calling(
    api_base_url: str,
    api_key: str,
    api_model: str,
    tool_registry: ToolRegistry,
) -> tuple[bool, str, str]:
    """一键检测外部 API 连通性与工具调用能力，返回 (是否可用, 推荐模式 native|prompt, 诊断说明)。"""
    base = api_base_url.strip().rstrip("/")
    if not base:
        return False, "auto", "请先填写外部 API 地址。"
    url = base if base.endswith("/chat/completions") else f"{base}/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key.strip():
        headers["Authorization"] = f"Bearer {api_key.strip()}"
    model = api_model.strip() or "deepseek-chat"
    tools_schema = tool_registry.get_openai_schemas(
        enable_local=True, enable_web=False, enable_platform=False
    )

    native_payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "你是本地桌面助手，请调用 get_current_time 工具来回答时间。"},
            {"role": "user", "content": "现在几点了？"},
        ],
        "tools": tools_schema,
        "tool_choice": "auto",
        "max_tokens": 128,
        "stream": False,
    }
    use_trust_env = not _is_loopback_url(url)
    try:
        with httpx.Client(timeout=20.0, trust_env=use_trust_env) as client:
            r = client.post(url, headers=headers, json=native_payload)
        if r.status_code == 200:
            data = r.json()
            msg = (data.get("choices") or [{}])[0].get("message") or {}
            tcs = msg.get("tool_calls") or []
            if tcs:
                fn_name = tcs[0].get("function", {}).get("name", "")
                return True, "native", f"✅ 原生工具调用测试通过！（模型成功触发 {fn_name}）"
            native_note = f"API 连通但未触发原生 tool_calls（回复：{str(msg.get('content', ''))[:60]}）"
        else:
            native_note = f"原生 tools 返回 HTTP {r.status_code}：{r.text[:160]}"
    except Exception as e:
        return False, "auto", f"❌ 无法连接 API：{e}"

    prompt_payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": _build_prompt_tool_protocol(tools_schema)},
            {"role": "user", "content": "帮我查看现在电脑音量是多少"},
        ],
        "max_tokens": 128,
        "stream": False,
    }
    try:
        with httpx.Client(timeout=20.0, trust_env=use_trust_env) as client:
            r2 = client.post(url, headers=headers, json=prompt_payload)
        if r2.status_code == 200:
            content = str(((r2.json().get("choices") or [{}])[0].get("message") or {}).get("content") or "")
            _, calls = _extract_prompt_tool_calls(content)
            if calls:
                return (
                    True,
                    "prompt",
                    f"⚠️ {native_note}\n\n✅ 已自动验证【兼容指令模式】可用（成功触发 {calls[0]['function']['name']}）！\n"
                    "已为你切换为「兼容指令模式」，点击保存后即可正常打开/关闭软件和调音量。",
                )
            return (
                False,
                "prompt",
                f"⚠️ {native_note}\n兼容指令模式测试返回：{content[:120]}\n建议检查模型名是否正确。",
            )
        return False, "auto", f"❌ API 返回 HTTP {r2.status_code}：{r2.text[:200]}"
    except Exception as e:
        return False, "auto", f"❌ 兼容模式测试失败：{e}"
