export default {
  async fetch(request, env) {
    const url = new URL(request.url);

    if (request.method === "GET" && url.pathname === "/next-topic") {
      if (request.headers.get("Authorization") !== `Bearer ${env.PIPELINE_SECRET}`) {
        return new Response("Unauthorized", { status: 401 });
      }
      const topic = await env.BOT_KV.get("approved_topic");
      return Response.json({ topic: topic || null });
    }

    if (request.method === "POST" && url.pathname === "/mark-done") {
      if (request.headers.get("Authorization") !== `Bearer ${env.PIPELINE_SECRET}`) {
        return new Response("Unauthorized", { status: 401 });
      }
      const current = await env.BOT_KV.get("approved_topic");
      if (current) {
        await env.BOT_KV.put("last_run_topic", current);
        await env.BOT_KV.delete("approved_topic");
      }
      return Response.json({ archived: current || null });
    }

    if (request.method === "POST" && url.pathname === "/webhook") {
      const update = await request.json();

      if (update.callback_query) {
        const cb = update.callback_query;
        if (String(cb.from.id) !== String(env.ALLOWED_CHAT_ID)) return new Response("OK");
        const chatId = cb.message.chat.id;

        if (cb.data === "titles") {
          const idea = await env.BOT_KV.get("approved_topic");
          if (!idea) {
            await answerCallback(env.TG_TOKEN, cb.id, "No idea saved yet.");
            return new Response("OK");
          }
          await answerCallback(env.TG_TOKEN, cb.id, "Generating 3 title angles...");
          const aiRes = await env.AI.run("@cf/meta/llama-3.3-70b-instruct-fp8-fast", {
            messages: [
              {
                role: "user",
                content:
                  `For this YouTube video idea: "${idea}"\n` +
                  "Write 3 high-CTR titles (calm, analytical, zero-hype self-improvement and psychology tone, no em dashes). " +
                  "Label each as [Browse] or [Search] and suggest a 2-4 word thumbnail text for each.",
              },
            ],
          });
          await sendTelegram(env.TG_TOKEN, chatId, (aiRes.response || "").slice(0, 3800));
        } else if (cb.data === "clear") {
          await env.BOT_KV.delete("approved_topic");
          await answerCallback(env.TG_TOKEN, cb.id, "Cleared.");
          await sendTelegram(env.TG_TOKEN, chatId, "Cleared Monday's topic. Send any new idea whenever you're ready.");
        } else if (cb.data.startsWith("requeue:")) {
          const lastTopic = await env.BOT_KV.get("last_run_topic");
          if (lastTopic) {
            await env.BOT_KV.put("approved_topic", lastTopic);
            await answerCallback(env.TG_TOKEN, cb.id, "Re-queued topic for next run.");
          } else {
            await answerCallback(env.TG_TOKEN, cb.id, "No previous topic found.");
          }
        } else if (cb.data.startsWith("ack:")) {
          await answerCallback(env.TG_TOKEN, cb.id, "Batch confirmed. Scheduled uploads active.");
        }
        return new Response("OK");
      }

      const msg = update.message;
      if (!msg?.text || String(msg.chat.id) !== String(env.ALLOWED_CHAT_ID)) {
        return new Response("OK");
      }

      const chatId = msg.chat.id;
      const text = msg.text.trim();

      if (text === "/start" || text === "/help") {
        await sendTelegram(
          env.TG_TOKEN,
          chatId,
          "Send ANY message directly to set your own idea for Monday's video.\n\nOther commands:\n/suggest - Get 3 AI topic ideas\n/status - View queued Monday topic\n/clear - Clear queued topic"
        );
      } else if (text === "/suggest") {
        await sendTelegram(env.TG_TOKEN, chatId, "Researching 3 video angles...");
        const nichePrompt =
          (await env.BOT_KV.get("niche_brainstorm_prompt")) ||
          "Suggest 3 high-curiosity educational YouTube video ideas with a title and 1-sentence hook.";

        const aiRes = await env.AI.run("@cf/meta/llama-3.3-70b-instruct-fp8-fast", {
          messages: [{ role: "user", content: nichePrompt }],
        });
        const reply = (aiRes.response || "No suggestions returned.").slice(0, 3800);
        await sendTelegram(
          env.TG_TOKEN,
          chatId,
          `${reply}\n\nTo pick one or use your own, just type and send your topic directly in this chat.`
        );
      } else if (text === "/idea") {
        await sendTelegram(env.TG_TOKEN, chatId, "Type and send your video idea or rough notes now:");
      } else if (text === "/status") {
        const queued = await env.BOT_KV.get("approved_topic");
        await sendTelegram(
          env.TG_TOKEN,
          chatId,
          queued ? `Queued Monday topic:\n"${queued}"` : "No topic queued yet. Just type your idea here or send /suggest."
        );
      } else if (text === "/clear") {
        await env.BOT_KV.delete("approved_topic");
        await sendTelegram(env.TG_TOKEN, chatId, "Cleared the queued topic.");
      } else {
        const idea = text.startsWith("/idea ") ? text.slice(6).trim() : text;
        await env.BOT_KV.put("approved_topic", idea);

        await sendTelegram(env.TG_TOKEN, chatId, `Locked in your idea for Monday:\n"${idea}"`, {
          inline_keyboard: [
            [
              { text: "Generate 3 Title Angles", callback_data: "titles" },
              { text: "Clear", callback_data: "clear" },
            ],
          ],
        });
      }

      return new Response("OK");
    }

    return new Response("Telegram Intake Worker Active");
  },
};

async function sendTelegram(token, chatId, text, replyMarkup = null) {
  const payload = { chat_id: chatId, text };
  if (replyMarkup) payload.reply_markup = replyMarkup;
  await fetch(`https://api.telegram.org/bot${token}/sendMessage`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

async function answerCallback(token, callbackId, text) {
  await fetch(`https://api.telegram.org/bot${token}/answerCallbackQuery`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ callback_query_id: callbackId, text }),
  });
}
