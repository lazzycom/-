"""
Бот-модератор для Telegram-чата.

1) Порнография (картинки, стикеры, кадры из видео/гифок/кружков, ссылки на порносайты):
   сообщение удаляется, автор получает короткий мут. Тёмные кадры предварительно осветляются.
   Любой участник может ответить на сообщение с тегом бота («@бот здесь порно») — бот перепроверит его глубже.
2) Оскорбления владельца чата: сообщение удаляется, автор получает мут.
3) Оскорбления @religionterror: бот просто отвечает «красавчик».

Переменные окружения — см. блок «Настройки» ниже.
"""
import asyncio
import base64
import html
import io
import logging
import os
import re
import tempfile
import time
from pathlib import Path
from datetime import datetime, timedelta, timezone

import aiohttp
from aiogram import Bot, Dispatcher, F, Router
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ChatMemberStatus, ParseMode
from aiogram.exceptions import TelegramBadRequest, TelegramForbiddenError
from aiogram.filters import CommandStart
from aiogram.types import ChatPermissions, FSInputFile, Message
from aiohttp import web

# ───────────────────────── Настройки ─────────────────────────
BOT_TOKEN = os.environ["BOT_TOKEN"]                                       # токен от @BotFather
COHERE_API_KEY = os.getenv("COHERE_API_KEY", "").strip()                  # ключ Cohere (для картинок и умной проверки оскорблений)
OWNER_USERNAME = os.getenv("OWNER_USERNAME", "mediatory").lstrip("@").lower()   # ник владельца без @
MUTE_MINUTES = int(os.getenv("MUTE_MINUTES", "10"))                       # длительность мута
PORN_MUTE_SECONDS = int(os.getenv("PORN_MUTE_SECONDS", "150"))            # мут за порно в секундах (150 = 2.5 мин, 0 — только удалять)
PRAISE_USERNAME = os.getenv("PRAISE_USERNAME", "religionterror").lstrip("@").lower()   # за оскорбление этого ника бот отвечает «красавчик»
PRAISE_TEXT = os.getenv("PRAISE_TEXT", "")
PRAISE_COOLDOWN = int(os.getenv("PRAISE_COOLDOWN", "3600"))                # не чаще одного «красавчика» в чат раз в столько секунд (3600 = час)
VIDEO_FRAMES = int(os.getenv("VIDEO_FRAMES", "4"))                        # сколько кадров проверять из видео/кружка/гифки
PORN_STRICT = os.getenv("PORN_STRICT", "0") == "1"                        # 0 — наказывать только за явную наготу; 1 — и за сомнительные/тёмные кадры
NOTICE_TTL = int(os.getenv("NOTICE_TTL", "8"))                           # через сколько секунд удалять уведомления бота
CHAT_MODEL = os.getenv("COHERE_CHAT_MODEL", "command-a-03-2025")
VISION_MODEL = os.getenv("COHERE_VISION_MODEL", "command-a-vision-07-2025")

COHERE_URL = "https://api.cohere.com/v2/chat"
GROUP = F.chat.type.in_({"group", "supergroup"})

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("modbot")
router = Router()

http: aiohttp.ClientSession | None = None
cohere_sem = asyncio.Semaphore(4)
staff_cache: dict[int, tuple[float, set[int], int | None]] = {}
punished: dict[tuple[int, int], float] = {}
bg_tasks: set[asyncio.Task] = set()
praised: set[tuple[int, int]] = set()
praise_last: dict[int, float] = {}
IMG_DIR = Path(__file__).parent / "images"
GIF_PORN = "muted.png"            # картинка «Замьюченный» — мут за порно
GIF_INSULT = "muted.png"          # картинка «Замьюченный» — мут за оскорбление владельца
GIF_PRAISE = "krasavchik.png"     # картинка «Красавчик» — ответ на оскорбление @religionterror
gif_ids: dict[str, str] = {}      # кэш file_id, чтобы не загружать картинку каждый раз
report_last: dict[int, float] = {}
BOT_USERNAME = ""


# ───────────────────────── Cohere ─────────────────────────

async def cohere_chat(model: str, messages: list[dict], max_tokens: int = 8) -> str:
    """Один запрос в Cohere. При любой ошибке возвращает пустую строку."""
    if not COHERE_API_KEY or http is None:
        return ""
    body = {"model": model, "messages": messages, "temperature": 0, "max_tokens": max_tokens}
    headers = {"Authorization": f"Bearer {COHERE_API_KEY}", "Content-Type": "application/json"}
    try:
        async with cohere_sem:
            async with http.post(
                COHERE_URL, json=body, headers=headers, timeout=aiohttp.ClientTimeout(total=30)
            ) as r:
                data = await r.json(content_type=None)
                if r.status != 200:
                    log.warning("Cohere %s: %s", r.status, str(data)[:300])
                    return ""
    except Exception as e:  # сеть, таймаут и т.п.
        log.warning("Cohere error: %r", e)
        return ""
    content = (data.get("message") or {}).get("content") or []
    return "".join(c.get("text", "") for c in content if c.get("type") == "text").strip()


VISION_PROMPT = (
    "You are a content-safety classifier for a chat moderation system. "
    "The image may be dark, blurry or low quality (a frame from a video or a round video message): "
    "judge it anyway, but be CONSERVATIVE.\n"
    "Answer with exactly ONE word:\n"
    "EXPLICIT — ONLY when nudity is clearly and unmistakably visible: bare buttocks, bare breasts or nipples, "
    "genitals, or a sex act, real or drawn. The nude body part must be plainly recognizable.\n"
    "SUGGESTIVE — anything partial or uncertain: partly covered or barely visible body parts, underboob or sideboob, "
    "cleavage, underwear, lingerie, swimwear, shirtless torso, bare legs or back, erotic posing, "
    "or a dark/blurry/cropped image where you cannot clearly tell whether nudity is shown.\n"
    "SAFE — everything else (normal photos, faces, clothed people, memes, medical or artistic non-sexual content, screenshots).\n"
    + ("If a dark or cropped picture most likely shows a naked body or intimate body part, answer EXPLICIT.\n" if PORN_STRICT else
       "If you are not sure that nudity is clearly visible, do NOT answer EXPLICIT.\n")
    + "Answer only: EXPLICIT, SUGGESTIVE or SAFE."
)

INSULT_PROMPT = (
    "Ты модератор русскоязычного чата. Тебе дают сообщение, которое адресовано определённому человеку "
    "(«цели»): через @упоминание или ответом на его сообщение. Определи, оскорбляет ли автор САМУ ЦЕЛЬ: "
    "оскорбления, унижения, обзывательства, мат или угрозы лично в её адрес.\n"
    "Это OK (не оскорбление цели), если: ругань, угрозы или грубые слова относятся к ТРЕТЬЕМУ лицу "
    "(например, цель рассказывает про своего мужа, врага или знакомого, а автор советует или проклинает именно его), "
    "если это сочувствие, совет, шутка без унижения цели, обычный вопрос, резкая критика без оскорблений. "
    "Местоимения «он/его/ей/её» всегда уточняй по контексту: если из контекста видно, что речь не о цели — это OK. "
    "Когда не уверен, что оскорбление направлено именно на цель — отвечай OK.\n"
    "Ответь одним словом: INSULT или OK."
)


def sniff_mime(b: bytes) -> str | None:
    if b[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if b[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if b[:4] == b"RIFF" and b[8:12] == b"WEBP":
        return "image/webp"
    if b[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    return None


def enhance_image(data: bytes) -> bytes | None:
    """Открывает картинку, уменьшает и, если она тёмная, осветляет — чтобы нейросеть лучше видела."""
    try:
        from PIL import Image, ImageOps, ImageStat
        img = Image.open(io.BytesIO(data))
        img.load()
        if getattr(img, "is_animated", False):
            img.seek(0)
        img = img.convert("RGB")
        img.thumbnail((1280, 1280))
        mean = ImageStat.Stat(img.convert("L")).mean[0]
        if mean < 100:
            img = ImageOps.autocontrast(img, cutoff=1)
            mean = ImageStat.Stat(img.convert("L")).mean[0]
            if mean < 120:
                gamma = 0.55 if mean < 70 else 0.75
                img = img.point([int(255 * ((v / 255) ** gamma)) for v in range(256)] * 3)
        out = io.BytesIO()
        img.save(out, "JPEG", quality=90)
        return out.getvalue()
    except Exception as e:
        log.warning("enhance failed: %r", e)
        return None


def extract_frames(video: bytes, n: int) -> list[bytes]:
    """Достаёт n равномерно распределённых кадров из видео (JPEG)."""
    try:
        import cv2
    except Exception as e:
        log.warning("opencv недоступен: %r", e)
        return []
    frames: list[bytes] = []
    with tempfile.NamedTemporaryFile(suffix=".mp4") as f:
        f.write(video)
        f.flush()
        cap = cv2.VideoCapture(f.name)
        try:
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            idxs = [int(total * (k + 0.5) / n) for k in range(n)] if total > 1 else [0]
            for idx in dict.fromkeys(idxs):
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, fr = cap.read()
                if not ok and idx != 0:
                    continue
                if ok:
                    ok2, buf = cv2.imencode(".jpg", fr)
                    if ok2:
                        frames.append(buf.tobytes())
        finally:
            cap.release()
    return frames


async def download_bytes(bot: Bot, file_id: str) -> bytes:
    buf = io.BytesIO()
    try:
        await bot.download(file_id, destination=buf)
    except Exception as e:
        log.warning("download failed: %r", e)
        return b""
    return buf.getvalue()


async def collect_images(bot: Bot, m: Message, frames: int = VIDEO_FRAMES) -> list[bytes]:
    """Список JPEG-картинок для проверки: фото, стикер, кадры видео/кружка/гифки, превью."""
    out: list[bytes] = []

    async def add_image(file_id: str) -> None:
        data = await download_bytes(bot, file_id)
        if data and len(data) <= 8_000_000:
            img = await asyncio.to_thread(enhance_image, data)
            if img:
                out.append(img)

    async def add_video(obj, thumb) -> None:
        got = 0
        if obj.file_size is None or obj.file_size <= 15_000_000:
            data = await download_bytes(bot, obj.file_id)
            if data:
                for fr in await asyncio.to_thread(extract_frames, data, frames):
                    img = await asyncio.to_thread(enhance_image, fr)
                    if img:
                        out.append(img)
                        got += 1
        if got == 0 and thumb:
            await add_image(thumb.file_id)

    if m.photo:
        sizes = [p for p in m.photo if (p.file_size or 0) <= 4_000_000] or m.photo[:1]
        await add_image(sizes[-1].file_id)
    if m.sticker:
        s = m.sticker
        if s.is_video:
            await add_video(s, s.thumbnail)
        elif s.is_animated:
            if s.thumbnail:
                await add_image(s.thumbnail.file_id)
        else:
            await add_image(s.file_id)
    for obj in (m.video, m.animation, m.video_note):
        if obj:
            await add_video(obj, obj.thumbnail)
    d = m.document
    if d:
        if (d.mime_type or "").startswith("image/") and (d.file_size or 0) <= 4_000_000:
            await add_image(d.file_id)
        elif (d.mime_type or "").startswith("video/"):
            await add_video(d, d.thumbnail)
        elif d.thumbnail:
            await add_image(d.thumbnail.file_id)
    return out


async def classify_jpeg(data: bytes) -> str:
    """EXPLICIT / SUGGESTIVE / SAFE или пустая строка, если определить не удалось."""
    url = f"data:image/jpeg;base64,{base64.b64encode(data).decode()}"
    out = await cohere_chat(
        VISION_MODEL,
        [{"role": "user", "content": [
            {"type": "text", "text": VISION_PROMPT},
            {"type": "image_url", "image_url": {"url": url}},
        ]}],
    )
    up = out.upper()
    for label in ("EXPLICIT", "SUGGESTIVE", "SAFE"):
        if label in up:
            return label
    if out:
        log.info("Непонятный ответ классификатора: %r", out[:100])
    return ""


async def has_explicit(bot: Bot, m: Message, frames: int = VIDEO_FRAMES, limit: int = 8) -> bool:
    images = (await collect_images(bot, m, frames))[:limit]
    if not images:
        return False
    labels = await asyncio.gather(*(classify_jpeg(img) for img in images))
    log.info("labels chat=%s msg=%s: %s", m.chat.id, m.message_id, labels)
    return "EXPLICIT" in labels


# ───────────────────────── текстовые правила ─────────────────────────

LOOKALIKE = str.maketrans("abcehkmoptxy", "авсенкмортху")


def norm(text: str) -> str:
    """нижний регистр, ё→е, латиница→кириллица, без знаков, повторы букв схлопнуты."""
    t = text.lower().replace("ё", "е").translate(LOOKALIKE)
    t = re.sub(r"[^а-яa-z0-9]+", " ", t)
    return re.sub(r"(.)\1+", r"\1", t)


# Слова-оскорбления (в схлопнутой форме: «долбоеб», «конченый» и т.д.).
INSULT_STEMS = [
    "дебил", "долбоеб", "далбаеб", "долбаеб", "далбоеб", "долбоящер", "идиот", "кретин", "урод",
    "тупица", "тупорыл", "тупой", "тупая", "тупое", "тупые", "кончен", "мраз", "ублюд",
    "пидор", "пидар", "пидр", "гандон", "гондон", "скотин", "падла", "хуесос", "хуйл", "еблан",
    "шлюх", "дурак", "дегенерат", "ничтожеств", "придур", "сука", "суки", "сучар", "сучк",
    "отброс", "выродок", "выродк", "уебок", "уебан", "мудак", "мудил", "говнюк", "клоун",
    "тварь", "твари", "залуп", "дебилоид", "нищеброд", "чмошник",
]
INSULT_RE = re.compile(
    r"\b(?:" + "|".join(INSULT_STEMS) + r")\w{0,3}\b"
    r"|\b(?:чмо|лох|лохи|лоха|лошара)\b"
    r"|\b(?:иди|идите|пошел|пошла|пошли)\s+(?:на\s*хуй|нахуй|нах|на\s*хер|нахер)\w*"
)
PROFANITY_RE = re.compile(r"\b(?:хуй|хуе|хуя|хуи|пизд|ебат|ебал|ебан|бля|блят|сран|говн)\w*")
SECOND_PERSON_RE = re.compile(r"\b(?:ты|тебя|тебе|тобой|твой|твоя|твои|твое|вы|вас|вам|тя)\b")

PORN_LINK_RE = re.compile(
    r"(?:pornhub|xvideos|xnxx|xhamster|redtube|youporn|chaturbate|stripchat|brazzers|"
    r"rule34|nhentai|e-hentai|hentaihaven|onlyfans\.com|fansly\.com|porn\w*\.(?:com|org|net|tv|xxx)|\.xxx\b)",
    re.I,
)


def reply_context(m: Message) -> str:
    """Текст сообщения, на которое ответили, с именем автора (для понимания, о ком речь)."""
    r = m.reply_to_message
    if not r:
        return ""
    body = (r.text or r.caption or "").strip()
    if not body:
        return ""
    who = r.from_user.full_name if r.from_user else "кто-то"
    uname = f" (@{r.from_user.username})" if r.from_user and r.from_user.username else ""
    return f"{who}{uname}: {body[:400]}"


async def is_insult(text: str, target: str = "владелец чата", context: str = "") -> bool:
    """Оскорбляет ли текст именно цель. context — сообщение, на которое отвечают."""
    n = norm(text)
    if INSULT_RE.search(n) and not context:
        return True     # явное оскорбление без reply — сразу, без нейросети
    if COHERE_API_KEY and len(n) >= 3:
        user_msg = f"Цель: {target}\n"
        if context:
            user_msg += f"Сообщение, на которое отвечают (контекст):\n{context}\n"
        user_msg += f"Проверяемое сообщение:\n{text[:600]}"
        out = await cohere_chat(
            CHAT_MODEL,
            [{"role": "system", "content": INSULT_PROMPT},
             {"role": "user", "content": user_msg}],
        )
        if out:
            return out.upper().startswith("INSULT")
    if INSULT_RE.search(n):
        return True
    # запасной вариант без нейросети: мат + обращение на «ты/вы»
    return bool(PROFANITY_RE.search(n) and SECOND_PERSON_RE.search(n))


# ───────────────────────── помощники ─────────────────────────

def mention(user) -> str:
    return f'<a href="tg://user?id={user.id}">{html.escape(user.full_name)}</a>'


def spawn(coro) -> None:
    t = asyncio.create_task(coro)
    bg_tasks.add(t)
    t.add_done_callback(bg_tasks.discard)


async def delete_later(bot: Bot, chat_id: int, message_id: int, delay: int) -> None:
    await asyncio.sleep(delay)
    try:
        await bot.delete_message(chat_id, message_id)
    except (TelegramBadRequest, TelegramForbiddenError):
        pass


async def notice(bot: Bot, chat_id: int, text: str) -> None:
    try:
        msg = await bot.send_message(chat_id, text)
    except (TelegramBadRequest, TelegramForbiddenError):
        return
    if NOTICE_TTL > 0:
        spawn(delete_later(bot, chat_id, msg.message_id, NOTICE_TTL))


async def send_gif(bot: Bot, chat_id: int, name: str, caption: str = "", reply_to: int | None = None) -> int | None:
    """Отправляет картинку из папки images/. Возвращает message_id или None, если не вышло."""
    src = gif_ids.get(name)
    if src is None:
        path = IMG_DIR / name
        if not path.exists():
            log.warning("Нет файла картинки: %s", path)
            return None
        src = FSInputFile(path)
    try:
        msg = await bot.send_photo(
            chat_id, src, caption=caption or None,
            reply_to_message_id=reply_to, allow_sending_without_reply=True,
        )
    except (TelegramBadRequest, TelegramForbiddenError) as e:
        log.warning("Не могу отправить картинку %s: %s", name, e)
        gif_ids.pop(name, None)
        return None
    if msg.photo:
        gif_ids[name] = msg.photo[-1].file_id
    return msg.message_id


async def notice_gif(bot: Bot, chat_id: int, text: str, gif: str) -> None:
    """Уведомление картинкой с подписью (если гифки нет — обычным текстом). Удаляется через NOTICE_TTL."""
    mid = await send_gif(bot, chat_id, gif, caption=text)
    if mid is None:
        await notice(bot, chat_id, text)
    elif NOTICE_TTL > 0:
        spawn(delete_later(bot, chat_id, mid, NOTICE_TTL))


async def safe_delete(m: Message) -> None:
    try:
        await m.delete()
    except (TelegramBadRequest, TelegramForbiddenError) as e:
        log.warning("Не могу удалить сообщение: %s (нужно право «Удалять сообщения»)", e)


async def chat_staff(bot: Bot, chat_id: int) -> tuple[set[int], int | None]:
    """ID админов чата и ID создателя (кэш на 2 минуты)."""
    now = time.time()
    cached = staff_cache.get(chat_id)
    if cached and now - cached[0] < 120:
        return cached[1], cached[2]
    try:
        admins = await bot.get_chat_administrators(chat_id)
    except (TelegramBadRequest, TelegramForbiddenError):
        return set(), None
    ids = {a.user.id for a in admins}
    owner = next((a.user.id for a in admins if a.status == ChatMemberStatus.CREATOR), None)
    staff_cache[chat_id] = (now, ids, owner)
    return ids, owner


def directed_at_user(m: Message, text: str, username: str, user_id: int | None = None) -> bool:
    """Сообщение адресовано пользователю: ответ ему или упоминание @ника."""
    r = m.reply_to_message
    if r and r.from_user:
        u = r.from_user
        if (u.username or "").lower() == username or (user_id and u.id == user_id):
            return True
    for e in (m.entities or m.caption_entities or []):
        if e.type == "text_mention" and e.user:
            if (e.user.username or "").lower() == username or (user_id and e.user.id == user_id):
                return True
    return bool(re.search(rf"@{re.escape(username)}\b", text, re.I))


def directed_at_owner(m: Message, text: str, owner_id: int | None) -> bool:
    """Сообщение адресовано владельцу: ответ ему или упоминание @mediatory."""
    return directed_at_user(m, text, OWNER_USERNAME, owner_id)


# ───────────────────────── наказания ─────────────────────────

def fmt_duration(secs: int) -> str:
    mins = secs / 60
    return f"{mins:g} мин".replace(".", ",") if secs % 60 else f"{secs // 60} мин"


async def punish_porn(m: Message, bot: Bot, why: str) -> None:
    key = (m.chat.id, m.from_user.id)
    already = key in punished
    punished[key] = time.time()
    await safe_delete(m)
    if already:
        return          # это вторая картинка из альбома — уже наказан
    log.info("PORN chat=%s user=%s (%s)", m.chat.id, m.from_user.id, why)
    if PORN_MUTE_SECONDS > 0:
        secs = max(PORN_MUTE_SECONDS, 30)   # Telegram игнорирует мут короче 30 сек (считает вечным)
        until = datetime.now(timezone.utc) + timedelta(seconds=secs)
        try:
            await bot.restrict_chat_member(
                m.chat.id, m.from_user.id,
                permissions=ChatPermissions(can_send_messages=False),
                until_date=until,
            )
            await notice_gif(bot, m.chat.id, f"🔇 {mention(m.from_user)} получил мут на {fmt_duration(secs)} за порнографию.", GIF_PORN)
        except (TelegramBadRequest, TelegramForbiddenError) as e:
            log.warning("Не могу замутить: %s (нужно право «Блокировать пользователей»)", e)
            await notice(bot, m.chat.id, "⚠️ Не могу выдать мут: дайте мне право «Блокировать пользователей».")
    else:
        await notice(bot, m.chat.id, f"🚫 Сообщение {mention(m.from_user)} удалено: порнография.")


async def punish_insult(m: Message, bot: Bot) -> None:
    await safe_delete(m)
    log.info("INSULT chat=%s user=%s", m.chat.id, m.from_user.id)
    until = datetime.now(timezone.utc) + timedelta(minutes=MUTE_MINUTES)
    try:
        await bot.restrict_chat_member(
            m.chat.id, m.from_user.id,
            permissions=ChatPermissions(can_send_messages=False),
            until_date=until,
        )
        await notice_gif(
            bot, m.chat.id,
            f"🔇 {mention(m.from_user)} получил мут на {MUTE_MINUTES} мин. за оскорбление владельца чата.",
            GIF_INSULT,
        )
    except (TelegramBadRequest, TelegramForbiddenError) as e:
        log.warning("Не могу замутить: %s (нужно право «Блокировать пользователей»)", e)
        await notice(bot, m.chat.id, "⚠️ Не могу выдать мут: дайте мне право «Блокировать пользователей».")


# ───────────────────────── обработка сообщений ─────────────────────────

async def handle_report(m: Message, bot: Bot, staff: set[int]) -> bool:
    """Жалоба. Возвращает True, если сообщение было жалобой и обработано."""
    r = m.reply_to_message
    text = m.text or m.caption or ""
    if not (r and r.from_user and BOT_USERNAME and re.search(rf"@{re.escape(BOT_USERNAME)}\b", text, re.I)):
        return False
    if r.from_user.is_bot or r.sender_chat or r.from_user.id in staff:
        return True
    now = time.time()
    if now - report_last.get(m.chat.id, 0) < 15:
        return True     # не чаще раза в 15 сек на чат
    report_last[m.chat.id] = now
    if not COHERE_API_KEY:
        return True
    log.info("REPORT chat=%s by=%s on=%s", m.chat.id, m.from_user.id, r.message_id)
    if await has_explicit(bot, r, frames=max(VIDEO_FRAMES, 6), limit=10):
        await punish_porn(r, bot, "report")
    else:
        await notice(bot, m.chat.id, "🔍 Проверил внимательно — откровенного порно не нашёл.")
    return True


async def moderate(m: Message, bot: Bot) -> None:
    if m.from_user is None or m.from_user.is_bot or m.sender_chat:
        return          # анонимные админы, каналы и боты не трогаем
    uid = m.from_user.id

    staff, owner_id = await chat_staff(bot, m.chat.id)

    # жалоба: ответ на чужое сообщение с тегом бота («@бот здесь порно»)
    if await handle_report(m, bot, staff):
        return

    if uid in staff:
        return          # админов и владельца не трогаем

    # забаненного секунду назад (альбом) — молча чистим
    if time.time() - punished.get((m.chat.id, uid), 0) < 60:
        await safe_delete(m)
        return

    text = m.text or m.caption or ""

    # 1) порно: ссылки
    urls = text + " " + " ".join(e.url for e in (m.entities or m.caption_entities or []) if e.url)
    if PORN_LINK_RE.search(urls):
        await punish_porn(m, bot, "porn link")
        return

    # 2) порно: картинки, стикеры, кадры из видео/кружков/гифок
    if COHERE_API_KEY and await has_explicit(bot, m):
        await punish_porn(m, bot, "image")
        return

    # 3) оскорбления владельца
    if text and directed_at_owner(m, text, owner_id) and await is_insult(text, f"владелец чата (@{OWNER_USERNAME})", reply_context(m)):
        await punish_insult(m, bot)
        return

    # 4) оскорбления @religionterror — без наказания, отвечаем «красавчик» (не чаще раза в PRAISE_COOLDOWN сек на чат)
    if text and PRAISE_USERNAME and directed_at_user(m, text, PRAISE_USERNAME):
        if time.time() - praise_last.get(m.chat.id, 0) < PRAISE_COOLDOWN:
            return      # недавно уже отвечали — молчим (и Cohere зря не дёргаем)
        if not await is_insult(text, f"@{PRAISE_USERNAME}", reply_context(m)):
            return
        key = (m.chat.id, m.message_id)
        if key in praised:
            return      # на это сообщение уже ответили (например, после редактирования)
        praised.add(key)
        praise_last[m.chat.id] = time.time()
        if len(praised) > 5000:
            praised.clear()
        log.info("PRAISE chat=%s user=%s", m.chat.id, uid)
        if await send_gif(bot, m.chat.id, GIF_PRAISE, caption=PRAISE_TEXT, reply_to=m.message_id) is None and PRAISE_TEXT:
            try:
                await m.reply(PRAISE_TEXT)
            except (TelegramBadRequest, TelegramForbiddenError) as e:
                log.warning("Не могу ответить: %s", e)


router.message.register(moderate, GROUP)
router.edited_message.register(moderate, GROUP)


@router.message(CommandStart(), F.chat.type == "private")
async def private_start(m: Message):
    await m.answer(
        "🛡 Я модератор чата.\n\n"
        f"• Порно — удаляю и даю мут на {fmt_duration(PORN_MUTE_SECONDS)}.\n"
        f"• Оскорбления @{OWNER_USERNAME} — удаляю и даю мут на {MUTE_MINUTES} мин.\n\n"
        "Добавь меня в чат и сделай админом с правами «Удалять сообщения» и «Блокировать пользователей»."
    )


# ───────────────────────── запуск ─────────────────────────

async def start_web() -> None:
    """Мини-сервер для Render (если запущено как Web Service)."""
    port = os.getenv("PORT")
    if not port:
        return
    app = web.Application()
    app.router.add_get("/", lambda r: web.Response(text="ok"))
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "0.0.0.0", int(port)).start()


async def main() -> None:
    global http, BOT_USERNAME
    http = aiohttp.ClientSession()
    bot = Bot(BOT_TOKEN, default=DefaultBotProperties(parse_mode=ParseMode.HTML))
    BOT_USERNAME = ((await bot.me()).username or "").lower()
    dp = Dispatcher()
    dp.include_router(router)
    log.info(
        "Старт. Владелец: @%s, мут: %s мин, мут за порно: %s сек, Cohere: %s",
        OWNER_USERNAME, MUTE_MINUTES, PORN_MUTE_SECONDS, "ключ задан" if COHERE_API_KEY else "КЛЮЧ НЕ ЗАДАН",
    )
    await start_web()
    await bot.delete_webhook(drop_pending_updates=True)
    try:
        await dp.start_polling(bot, allowed_updates=["message", "edited_message"])
    finally:
        await http.close()


if __name__ == "__main__":
    asyncio.run(main())
