"""
Бот-модератор для Telegram-чата.

1) Порнография (картинки, стикеры, превью видео/гифок, ссылки на порносайты):
   сообщение удаляется, автор банится навсегда.
2) Оскорбления владельца чата (@mediatory): сообщение удаляется, автор получает мут на 1 час.

Переменные окружения — см. блок «Настройки» ниже.
"""
import asyncio
import base64
import html
import io
import logging
import os
import re
import time
from datetime import datetime, timedelta, timezone

import aiohttp
from aiogram import Bot, Dispatcher, F, Router
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ChatMemberStatus, ParseMode
from aiogram.exceptions import TelegramBadRequest, TelegramForbiddenError
from aiogram.filters import CommandStart
from aiogram.types import ChatPermissions, Message
from aiohttp import web

# ───────────────────────── Настройки ─────────────────────────
BOT_TOKEN = os.environ["BOT_TOKEN"]                                       # токен от @BotFather
COHERE_API_KEY = os.getenv("COHERE_API_KEY", "").strip()                  # ключ Cohere (для картинок и умной проверки оскорблений)
OWNER_USERNAME = os.getenv("OWNER_USERNAME", "mediatory").lstrip("@").lower()   # ник владельца без @
MUTE_MINUTES = int(os.getenv("MUTE_MINUTES", "10"))                       # длительность мута
PORN_MUTE_SECONDS = int(os.getenv("PORN_MUTE_SECONDS", "150"))            # мут за порно в секундах (150 = 2.5 мин, 0 — только удалять)
NOTICE_TTL = int(os.getenv("NOTICE_TTL", "30"))                           # через сколько секунд удалять уведомления бота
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
    "Look at the image and answer with exactly ONE word:\n"
    "EXPLICIT — pornography, real or drawn: visible genitals, female breasts, buttocks, or a sex act.\n"
    "SUGGESTIVE — lingerie, swimwear or erotic posing WITHOUT explicit nudity.\n"
    "SAFE — everything else (normal photos, memes, medical or artistic non-sexual content, screenshots).\n"
    "Answer only: EXPLICIT, SUGGESTIVE or SAFE."
)

INSULT_PROMPT = (
    "Ты модератор русскоязычного чата. Тебе дают сообщение, которое адресовано владельцу чата "
    "(через @упоминание или ответом на его сообщение). Определи, оскорбляет ли автор самого владельца: "
    "оскорбления, унижения, обзывательства, мат в его адрес, угрозы. "
    "Обычный вопрос, просьба, вежливая или резкая критика без оскорблений, шутка без унижения, "
    "мат не в адрес владельца — это OK. Ответь одним словом: INSULT или OK."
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


async def classify_image(bot: Bot, file_id: str) -> str:
    """EXPLICIT / SUGGESTIVE / SAFE или пустая строка, если определить не удалось."""
    buf = io.BytesIO()
    try:
        await bot.download(file_id, destination=buf)
    except Exception as e:
        log.warning("download failed: %r", e)
        return ""
    data = buf.getvalue()
    mime = sniff_mime(data) if data else None
    if not mime or len(data) > 5_000_000:
        return ""
    url = f"data:{mime};base64,{base64.b64encode(data).decode()}"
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


async def is_insult(text: str) -> bool:
    n = norm(text)
    if INSULT_RE.search(n):
        return True
    if COHERE_API_KEY and len(n) >= 3:
        out = await cohere_chat(
            CHAT_MODEL,
            [{"role": "system", "content": INSULT_PROMPT},
             {"role": "user", "content": text[:600]}],
        )
        if out:
            return out.upper().startswith("INSULT")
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


def directed_at_owner(m: Message, text: str, owner_id: int | None) -> bool:
    """Сообщение адресовано владельцу: ответ ему или упоминание @mediatory."""
    r = m.reply_to_message
    if r and r.from_user:
        u = r.from_user
        if (u.username or "").lower() == OWNER_USERNAME or (owner_id and u.id == owner_id):
            return True
    for e in (m.entities or m.caption_entities or []):
        if e.type == "text_mention" and e.user:
            if (e.user.username or "").lower() == OWNER_USERNAME or (owner_id and e.user.id == owner_id):
                return True
    return bool(re.search(rf"@{re.escape(OWNER_USERNAME)}\b", text, re.I))


def media_file_ids(m: Message) -> list[str]:
    """Что отправить на проверку: само фото или превью видео/гифки/стикера."""
    out: list[str] = []
    if m.photo:
        sizes = [p for p in m.photo if (p.file_size or 0) <= 4_000_000] or m.photo[:1]
        out.append(sizes[-1].file_id)
    if m.sticker:
        s = m.sticker
        if not s.is_animated and not s.is_video:
            out.append(s.file_id)
        elif s.thumbnail:
            out.append(s.thumbnail.file_id)
    for obj in (m.video, m.animation, m.video_note):
        if obj and obj.thumbnail:
            out.append(obj.thumbnail.file_id)
    d = m.document
    if d:
        if (d.mime_type or "").startswith("image/") and (d.file_size or 0) <= 4_000_000:
            out.append(d.file_id)
        elif d.thumbnail:
            out.append(d.thumbnail.file_id)
    return out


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
            await notice(bot, m.chat.id, f"🔇 {mention(m.from_user)} получил мут на {fmt_duration(secs)} за порнографию.")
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
        await notice(
            bot, m.chat.id,
            f"🔇 {mention(m.from_user)} получил мут на {MUTE_MINUTES} мин. за оскорбление владельца чата.",
        )
    except (TelegramBadRequest, TelegramForbiddenError) as e:
        log.warning("Не могу замутить: %s (нужно право «Блокировать пользователей»)", e)
        await notice(bot, m.chat.id, "⚠️ Не могу выдать мут: дайте мне право «Блокировать пользователей».")


# ───────────────────────── обработка сообщений ─────────────────────────

async def moderate(m: Message, bot: Bot) -> None:
    if m.from_user is None or m.from_user.is_bot or m.sender_chat:
        return          # анонимные админы, каналы и боты не трогаем
    uid = m.from_user.id

    staff, owner_id = await chat_staff(bot, m.chat.id)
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

    # 2) порно: картинки/превью
    if COHERE_API_KEY:
        for fid in media_file_ids(m)[:3]:
            label = await classify_image(bot, fid)
            if label == "EXPLICIT":
                await punish_porn(m, bot, "image")
                return

    # 3) оскорбления владельца
    if text and directed_at_owner(m, text, owner_id) and await is_insult(text):
        await punish_insult(m, bot)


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
    global http
    http = aiohttp.ClientSession()
    bot = Bot(BOT_TOKEN, default=DefaultBotProperties(parse_mode=ParseMode.HTML))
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
