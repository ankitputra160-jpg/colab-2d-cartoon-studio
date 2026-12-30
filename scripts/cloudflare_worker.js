/**
 * scripts/cloudflare_worker.js — 24x7 Telegram Bot Webhook for Colab 2D Cartoon Studio (Cloudflare Worker)
 *
 * Zero hardcoded secrets. Configure in Cloudflare Dashboard -> Settings -> Variables and Secrets:
 *   Required Secrets:
 *     - TELEGRAM_BOT_TOKEN : Telegram Bot API token
 *     - TELEGRAM_CHAT_IDS  : Authorized chat ID(s), comma-separated (e.g. "8146265514")
 *     - GH_PAT             : GitHub Personal Access Token (repo + workflow scopes)
 *   Recommended Secrets / Vars:
 *     - WEBHOOK_SECRET     : Secret token checked against X-Telegram-Bot-Api-Secret-Token
 *     - GH_REPO            : Default "ankitputra160-jpg/colab-2d-cartoon-studio"
 *     - COLAB_TUNNEL_URL   : Optional persistent HTTPS URL of live Colab bridge
 *     - GROQ_API_KEYS / OPENAI_API_KEYS / APINEX_API_KEYS : Optional LLM keys for Hindi/Hinglish chat routing
 *   Optional KV Binding:
 *     - STUDIO_KV          : Workers KV namespace storing runtime `colab_tunnel_url` via /connect
 */

const DEFAULT_REPO = "ankitputra160-jpg/colab-2d-cartoon-studio";
const WORKFLOW_FILE = "render_cartoon.yml";

const INTENT_SYSTEM_PROMPT = `You are the 24x7 Hindi/Hinglish AI Cartoon Studio Assistant for colab-2d-cartoon-studio.
Classify the user's Telegram message into strict JSON:
{
  "intent": "cartoon | status | queue | cancel | help | chat",
  "topic": "<concise cartoon topic/story or empty>",
  "ratio": "16:9 | 9:16",
  "duration_mode": "short | episode",
  "language": "hi | en",
  "run_id": "",
  "reply": "<helpful Hindi/Hinglish reply when intent is chat>"
}
Rules:
- Use "cartoon" when user asks to create/make/render a cartoon, kahani, story, short, reel, or episode.
- Set ratio="9:16" if user mentions shorts, reel, vertical, or 9:16; else "16:9".
- Set duration_mode="episode" if user asks for long/episode/5min/full story; else "short".
- Default language="hi" unless user explicitly writes English story request.
- Use "chat" for greetings or questions (do NOT trigger render).
Return valid JSON only.`;

function parseKeys(raw) {
  return String(raw || "")
    .split(/[,;\s\n]+/)
    .map((s) => s.trim())
    .filter(Boolean);
}

function stripFences(raw) {
  return String(raw || "")
    .replace(/<think>[\s\S]*?<\/think>/gi, "")
    .replace(/^```(?:json)?\s*/i, "")
    .replace(/\s*```$/i, "")
    .trim();
}

function extractJson(raw) {
  const cleaned = stripFences(raw);
  try {
    return JSON.parse(cleaned);
  } catch {
    const m = cleaned.match(/\{[\s\S]*\}/);
    if (m) {
      try {
        return JSON.parse(m[0]);
      } catch {
        return null;
      }
    }
    return null;
  }
}

async function sendTelegram(token, chatId, text) {
  if (!token || !chatId) return;
  await fetch(`https://api.telegram.org/bot${token}/sendMessage`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      chat_id: String(chatId),
      text: String(text).slice(0, 4000),
      disable_web_page_preview: true,
    }),
  });
}

async function ghRequest(ghToken, path, method = "GET", body = null) {
  if (!ghToken) return { status: 0, data: null };
  const opts = {
    method,
    headers: {
      Authorization: `Bearer ${ghToken}`,
      Accept: "application/vnd.github+json",
      "X-GitHub-Api-Version": "2022-11-28",
      "User-Agent": "colab-2d-cartoon-studio-cf-worker",
    },
  };
  if (body !== null) {
    opts.headers["Content-Type"] = "application/json";
    opts.body = JSON.stringify(body);
  }
  const resp = await fetch(`https://api.github.com${path}`, opts);
  const txt = await resp.text();
  let data = null;
  try {
    data = txt ? JSON.parse(txt) : null;
  } catch {
    data = null;
  }
  return { status: resp.status, data };
}

async function triggerWorkflow(repo, ghToken, inputs) {
  const res = await ghRequest(
    ghToken,
    `/repos/${repo}/actions/workflows/${WORKFLOW_FILE}/dispatches`,
    "POST",
    { ref: "main", inputs }
  );
  if (res.status >= 200 && res.status < 300) {
    return { ok: true, info: `https://github.com/${repo}/actions/workflows/${WORKFLOW_FILE}` };
  }
  return { ok: false, info: `GitHub HTTP ${res.status}` };
}

async function listRuns(repo, ghToken, perPage = 6) {
  const res = await ghRequest(
    ghToken,
    `/repos/${repo}/actions/workflows/${WORKFLOW_FILE}/runs?per_page=${perPage}`
  );
  return res.status === 200 && res.data?.workflow_runs ? res.data.workflow_runs : [];
}

async function getTunnelUrl(env) {
  if (env.STUDIO_KV) {
    try {
      const kvVal = await env.STUDIO_KV.get("colab_tunnel_url");
      if (kvVal) return kvVal.trim();
    } catch {
      // Ignore KV read error
    }
  }
  return String(env.COLAB_TUNNEL_URL || "").trim();
}

async function checkColabTunnel(env) {
  const url = await getTunnelUrl(env);
  if (!url) return { connected: false, url: "", info: null };
  try {
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), 3500);
    const resp = await fetch(`${url.replace(/\/+$/, "")}/health`, { signal: ctrl.signal });
    clearTimeout(timer);
    if (!resp.ok) return { connected: false, url, info: null };
    const info = await resp.json();
    return { connected: true, url: url.replace(/\/+$/, ""), info };
  } catch {
    return { connected: false, url, info: null };
  }
}

async function dispatchToColabTunnel(tunnelUrl, env, path, payload) {
  const headers = { "Content-Type": "application/json" };
  if (env.WEBHOOK_SECRET) headers["X-Bridge-Secret"] = env.WEBHOOK_SECRET;
  const resp = await fetch(`${tunnelUrl.replace(/\/+$/, "")}${path}`, {
    method: "POST",
    headers,
    body: JSON.stringify(payload),
  });
  return { ok: resp.ok, status: resp.status };
}

function parseCartoonFlags(rawArg) {
  let ratio = "16:9";
  let durationMode = "short";
  let lang = "hi";
  let topic = String(rawArg || "").trim();

  if (/(?:^|\s)(?:--ratio\s+9:16|--9:16|9:16|--shorts|\bshorts\b)(?=\s|$)/i.test(topic)) {
    ratio = "9:16";
    topic = topic.replace(/(?:^|\s)(?:--ratio\s+9:16|--9:16|9:16|--shorts|\bshorts\b)(?=\s|$)/gi, " ").trim();
  }
  if (/(?:^|\s)(?:--ratio\s+16:9|--16:9|16:9)(?=\s|$)/i.test(topic)) {
    topic = topic.replace(/(?:^|\s)(?:--ratio\s+16:9|--16:9|16:9)(?=\s|$)/gi, " ").trim();
  }
  if (/(?:^|\s)(?:--episode|\bepisode\b|\b5min\b|\blong\b)(?=\s|$)/i.test(topic)) {
    durationMode = "episode";
    topic = topic.replace(/(?:^|\s)(?:--episode|\bepisode\b|\b5min\b|\blong\b)(?=\s|$)/gi, " ").trim();
  }
  if (/(?:^|\s)--en(?=\s|$)/i.test(topic)) {
    lang = "en";
    topic = topic.replace(/(?:^|\s)--en(?=\s|$)/gi, " ").trim();
  } else if (/(?:^|\s)--hi(?=\s|$)/i.test(topic)) {
    topic = topic.replace(/(?:^|\s)--hi(?=\s|$)/gi, " ").trim();
  }
  return { topic, ratio, durationMode, lang };
}

async function callOpenAICompatible(endpoint, keys, models, prompt) {
  for (const key of keys) {
    for (const model of models) {
      try {
        const resp = await fetch(`${endpoint}/chat/completions`, {
          method: "POST",
          headers: {
            Authorization: `Bearer ${key}`,
            "Content-Type": "application/json",
          },
          body: JSON.stringify({
            model,
            messages: [
              { role: "system", content: INTENT_SYSTEM_PROMPT },
              { role: "user", content: prompt },
            ],
            temperature: 0.3,
            max_tokens: 350,
            response_format: { type: "json_object" },
          }),
        });
        if (!resp.ok) continue;
        const data = await resp.json();
        const parsed = extractJson(data?.choices?.[0]?.message?.content);
        if (parsed && parsed.intent) return parsed;
      } catch {
        // Rotate next key/model
      }
    }
  }
  return null;
}

async function runSmartBrain(userText, env) {
  const groqKeys = parseKeys(env.GROQ_API_KEYS || env.GROQ_API_KEY);
  if (groqKeys.length) {
    const r = await callOpenAICompatible(
      "https://api.groq.com/openai/v1",
      groqKeys,
      ["llama-3.3-70b-versatile", "openai/gpt-oss-20b"],
      userText
    );
    if (r) return r;
  }

  const openaiKeys = parseKeys(env.OPENAI_API_KEYS || env.OPENAI_API_KEY);
  if (openaiKeys.length) {
    const r = await callOpenAICompatible("https://api.openai.com/v1", openaiKeys, ["gpt-4o-mini"], userText);
    if (r) return r;
  }

  const apinexKeys = parseKeys(env.APINEX_API_KEYS || env.APINEX_API_KEY);
  if (apinexKeys.length) {
    const r = await callOpenAICompatible("https://apinex.bond/v1", apinexKeys, ["free/gemini-3.8-flash", "gpt-4o-mini"], userText);
    if (r) return r;
  }

  const ghKeys = parseKeys(env.GH_MODELS_TOKEN || env.GH_PAT);
  if (ghKeys.length) {
    const r = await callOpenAICompatible(
      "https://models.inference.ai.azure.com",
      ghKeys,
      ["gpt-4o-mini"],
      userText
    );
    if (r) return r;
  }

  return null;
}

async function dispatchCartoonJob({ topic, ratio, durationMode, lang }, chatId, env, repo, ghToken, botToken) {
  const cleanTopic = (topic || "राजू कुम्हार और सुनहरी लालटेन").trim();

  // Prefer live Colab GPU bridge when connected
  const tunnel = await checkColabTunnel(env);
  if (tunnel.connected) {
    const sent = await dispatchToColabTunnel(tunnel.url, env, "/render", {
      topic: cleanTopic,
      ratio,
      duration_mode: durationMode,
      language: lang,
      chat_id: chatId,
    });
    if (sent.ok) {
      await sendTelegram(
        botToken,
        chatId,
        `⚡ Colab GPU Tunnel Active — Render शुरू!\n📌 Topic: ${cleanTopic}\n📐 Ratio: ${ratio} | 🎙️ Chatterbox Hindi TTS\n📩 तैयार होते ही MP4 यहाँ भेज दिया जाएगा।`
      );
      return;
    }
  }

  // Default 24x7 Serverless Cloud Render via GitHub Actions
  if (!ghToken) {
    await sendTelegram(
      botToken,
      chatId,
      "❌ Worker Secret `GH_PAT` सेट नहीं है — Cloudflare Dashboard → Variables & Secrets में जोड़ें।"
    );
    return;
  }

  const res = await triggerWorkflow(repo, ghToken, {
    topic: cleanTopic.slice(0, 140),
    language: lang,
    ratio,
    duration_mode: durationMode,
    chat_id: String(chatId),
  });
  await sendTelegram(
    botToken,
    chatId,
    res.ok
      ? `🎬 24x7 Cloud 2D Cartoon Render शुरू!\n📌 Topic: ${cleanTopic}\n📐 Ratio: ${ratio} | 🎞️ Mode: ${durationMode}\n⏳ तैयार होते ही MP4 + Release लिंक + YouTube metadata यहीं आएगा।\n🔗 ${res.info}`
      : `❌ GitHub Actions dispatch failed: ${res.info}`
  );
}

async function handleSlashCommand(text, chatId, env, repo, ghToken, botToken) {
  const [rawCmd, ...rest] = text.trim().split(/\s+/);
  const cmd = rawCmd.split("@")[0].toLowerCase();
  const arg = rest.join(" ").trim();

  if (cmd === "/start" || cmd === "/help") {
    await sendTelegram(
      botToken,
      chatId,
      "🎬 Colab 2D Cartoon Studio — 24x7 Cloudflare Remote Bot\n\n" +
        "आप सीधे हिंदी/Hinglish में टॉपिक लिखें या नीचे के कमांड्स भेजें:\n" +
        "• /cartoon <topic> — 16:9 YouTube Cartoon Render\n" +
        "• /cartoon <topic> 9:16 — 9:16 Shorts Cartoon\n" +
        "• /cartoon <topic> episode — 6-Scene Story Mode\n" +
        "• /status — Cloudflare, Colab GPU Tunnel व Cloud Run स्टेटस\n" +
        "• /queue — चल रहे / पिछले Renders\n" +
        "• /cancel [run_id] — Active render रोकें\n" +
        "• /connect <tunnel_url> — Live Colab GPU जोड़ें\n" +
        "• /id — अपना Chat ID देखें"
    );
    return true;
  }

  if (cmd === "/id") {
    await sendTelegram(botToken, chatId, `🪪 Your Telegram Chat ID: \`${chatId}\``);
    return true;
  }

  if (cmd === "/connect") {
    if (!arg || !arg.startsWith("https://")) {
      await sendTelegram(botToken, chatId, "⚠️ Usage: /connect https://<your-tunnel>.trycloudflare.com");
      return true;
    }
    if (!env.STUDIO_KV) {
      await sendTelegram(
        botToken,
        chatId,
        "⚠️ Cloudflare Worker में `STUDIO_KV` KV binding नहीं जुड़ी है — Dashboard → Bindings में जोड़ें या `COLAB_TUNNEL_URL` variable सेट करें।"
      );
      return true;
    }
    await env.STUDIO_KV.put("colab_tunnel_url", arg.trim());
    const chk = await checkColabTunnel(env);
    await sendTelegram(
      botToken,
      chatId,
      chk.connected
        ? `✅ Colab GPU Bridge Connected!\n🔗 ${arg.trim()}\n🖥️ GPU: ${chk.info?.gpu || "Ready"}`
        : `💾 Tunnel URL saved (${arg.trim()}), लेकिन अभी /health respond नहीं कर रहा।`
    );
    return true;
  }

  if (cmd === "/disconnect") {
    if (env.STUDIO_KV) await env.STUDIO_KV.delete("colab_tunnel_url");
    await sendTelegram(botToken, chatId, "🔌 Colab GPU tunnel disconnected. /cartoon अब 24x7 GitHub Actions पर चलेगा।");
    return true;
  }

  if (cmd === "/status") {
    const tunnel = await checkColabTunnel(env);
    const lines = [
      "🎬 2D Cartoon Studio — 24x7 Status",
      "• Cloudflare Worker: ✅ Online (24x7 Webhook)",
      tunnel.connected
        ? `• Colab GPU Bridge: 🟢 Online (${tunnel.info?.gpu || "GPU"}, Assets: ${tunnel.info?.assets_ready ?? "?"}/108)`
        : "• Colab GPU Bridge: ⚪ Offline (GitHub Actions 24x7 Active)",
    ];
    if (ghToken) {
      const runs = await listRuns(repo, ghToken, 4);
      if (runs.length) {
        const latest = runs[0];
        lines.push(`• Latest Cloud Render: #${latest.run_number} [${latest.status}${latest.conclusion ? "/" + latest.conclusion : ""}]`);
        lines.push(`  🔗 ${latest.html_url}`);
      } else {
        lines.push("• Cloud Renders: अभी कोई run नहीं");
      }
    } else {
      lines.push("• GitHub Actions: ⚠️ GH_PAT missing in Worker Secrets");
    }
    await sendTelegram(botToken, chatId, lines.join("\n"));
    return true;
  }

  if (cmd === "/queue") {
    if (!ghToken) {
      await sendTelegram(botToken, chatId, "⚠️ GH_PAT missing in Cloudflare Worker Secrets.");
      return true;
    }
    const runs = await listRuns(repo, ghToken, 6);
    if (!runs.length) {
      await sendTelegram(botToken, chatId, "📭 अभी कोई Cartoon render run नहीं मिला।");
      return true;
    }
    const lines = runs.map(
      (r) => `• #${r.run_number} (id ${r.id}): ${r.status}${r.conclusion ? "/" + r.conclusion : ""} — ${r.html_url}`
    );
    await sendTelegram(botToken, chatId, "📋 Recent Cloud Cartoon Renders:\n" + lines.join("\n"));
    return true;
  }

  if (cmd === "/cancel") {
    if (!ghToken) {
      await sendTelegram(botToken, chatId, "⚠️ GH_PAT missing.");
      return true;
    }
    const cancelled = [];
    if (arg && /^\d+$/.test(arg)) {
      const r = await ghRequest(ghToken, `/repos/${repo}/actions/runs/${arg}/cancel`, "POST");
      if (r.status === 200 || r.status === 202) cancelled.push(arg);
    } else {
      const runs = await listRuns(repo, ghToken, 8);
      for (const run of runs) {
        if (["queued", "in_progress", "waiting"].includes(run.status)) {
          const r = await ghRequest(ghToken, `/repos/${repo}/actions/runs/${run.id}/cancel`, "POST");
          if (r.status === 200 || r.status === 202) cancelled.push(run.id);
        }
      }
    }
    await sendTelegram(
      botToken,
      chatId,
      cancelled.length ? `🛑 Cancelled Runs: ${cancelled.join(", ")}` : "ℹ️ Cancel करने के लिए कोई active run नहीं।"
    );
    return true;
  }

  if (cmd === "/assets") {
    const tunnel = await checkColabTunnel(env);
    if (tunnel.connected) {
      const sent = await dispatchToColabTunnel(tunnel.url, env, "/assets", { chat_id: chatId });
      await sendTelegram(
        botToken,
        chatId,
        sent.ok ? "🎨 Colab GPU 108-asset build triggered!" : `❌ Colab bridge HTTP ${sent.status}`
      );
    } else {
      await sendTelegram(
        botToken,
        chatId,
        "ℹ️ Colab GPU अभी offline है। Cloud renders में 108 procedural assets GitHub Actions पर auto-cache होते हैं। GPU AI assets के लिए Colab Cell 7 को /connect से जोड़ें।"
      );
    }
    return true;
  }

  if (cmd === "/cartoon") {
    if (!arg) {
      await sendTelegram(botToken, chatId, "⚠️ Usage: /cartoon <topic or Hindi script> [9:16|shorts] [episode]");
      return true;
    }
    const flags = parseCartoonFlags(arg);
    await dispatchCartoonJob(flags, chatId, env, repo, ghToken, botToken);
    return true;
  }

  return false;
}

async function processUpdate(update, env) {
  const msg = update?.message;
  const chatId = String(msg?.chat?.id || "");
  const text = String(msg?.text || "").trim();
  if (!chatId || !text) return;

  const botToken = String(env.TELEGRAM_BOT_TOKEN || "").trim();
  if (!botToken) return;

  const allowed = new Set(parseKeys(env.TELEGRAM_CHAT_IDS));
  if (allowed.size && !allowed.has(chatId)) {
    return;
  }

  const ghToken = String(env.GH_PAT || "").trim();
  const repo = String(env.GH_REPO || DEFAULT_REPO).trim();

  if (text.startsWith("/")) {
    const handled = await handleSlashCommand(text, chatId, env, repo, ghToken, botToken);
    if (handled) return;
  }

  // Optional smart AI brain for natural Hindi/Hinglish prompts
  const parsed = await runSmartBrain(text.replace(/^\/+/, "").trim(), env);
  if (parsed) {
    const intent = String(parsed.intent || "chat").toLowerCase();
    if (intent === "status") return handleSlashCommand("/status", chatId, env, repo, ghToken, botToken);
    if (intent === "queue") return handleSlashCommand("/queue", chatId, env, repo, ghToken, botToken);
    if (intent === "cancel") return handleSlashCommand(`/cancel ${parsed.run_id || ""}`.trim(), chatId, env, repo, ghToken, botToken);
    if (intent === "help") return handleSlashCommand("/help", chatId, env, repo, ghToken, botToken);
    if (intent === "cartoon" && parsed.topic) {
      return dispatchCartoonJob(
        {
          topic: String(parsed.topic).trim(),
          ratio: parsed.ratio === "9:16" ? "9:16" : "16:9",
          durationMode: parsed.duration_mode === "episode" ? "episode" : "short",
          lang: parsed.language === "en" ? "en" : "hi",
        },
        chatId,
        env,
        repo,
        ghToken,
        botToken
      );
    }
    if (parsed.reply) {
      await sendTelegram(botToken, chatId, parsed.reply);
      return;
    }
  }

  // Fallback keyword intent detector without external LLM keys
  if (/(?:cartoon|kahani|story|shorts?|reel|banao|render)/i.test(text) && text.length > 6) {
    const flags = parseCartoonFlags(text);
    return dispatchCartoonJob(flags, chatId, env, repo, ghToken, botToken);
  }

  await sendTelegram(
    botToken,
    chatId,
    "🤖 नमस्ते! नया कार्टून वीडियो बनाने के लिए `/cartoon <टॉपिक>` भेजें या स्टेटस के लिए `/status` टाइप करें।"
  );
}

export default {
  async fetch(request, env, ctx) {
    if (request.method === "GET") {
      return new Response(JSON.stringify({ status: "ok", service: "colab-2d-cartoon-studio-worker" }), {
        headers: { "Content-Type": "application/json" },
      });
    }
    if (request.method !== "POST") {
      return new Response("Method Not Allowed", { status: 405 });
    }

    if (env.WEBHOOK_SECRET) {
      const hdr = request.headers.get("X-Telegram-Bot-Api-Secret-Token") || "";
      if (hdr !== env.WEBHOOK_SECRET) {
        return new Response("Forbidden", { status: 403 });
      }
    }

    let update = null;
    try {
      update = await request.json();
    } catch {
      return new Response("Bad Request", { status: 400 });
    }

    ctx.waitUntil(processUpdate(update, env));
    return new Response("ok", { status: 200 });
  },
};
