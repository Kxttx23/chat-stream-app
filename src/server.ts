import { Hono } from "hono";
import { cors } from "hono/cors";
import { serveStatic } from "@hono/node-server/serve-static";
import { streamText, generateText } from "ai";
import { deepseek } from "@ai-sdk/deepseek";
import { google } from "@ai-sdk/google";
import { stream } from "hono/streaming";
import { createRequire } from "module";
import { readFile } from "node:fs/promises";
import { verifyToken } from "@clerk/backend";
import { Pool } from "pg";

// Hono context-ൽ userId എന്ന variable ഉണ്ടെന്ന് TypeScript-നെ അറിയിക്കുക
declare module "hono" {
  interface ContextVariableMap {
    userId: string;
  }
}

const require = createRequire(import.meta.url);
const pdfParseModule = require("pdf-parse");

// ---------- Neon Postgres Connection ----------
if (!process.env.DATABASE_URL) {
  throw new Error("DATABASE_URL is missing in .env");
}

const pool = new Pool({
  connectionString: process.env.DATABASE_URL,
  ssl: true,
  max: 10,
  idleTimeoutMillis: 30_000,
});

let dbInitialized = false;
async function ensureDb() {
  if (dbInitialized) return;
  await pool.query(`
    CREATE TABLE IF NOT EXISTS chat_sessions (
      id TEXT PRIMARY KEY,
      user_id TEXT NOT NULL,
      title TEXT,
      messages JSONB NOT NULL DEFAULT '[]',
      created_at TIMESTAMPTZ DEFAULT NOW(),
      updated_at TIMESTAMPTZ DEFAULT NOW()
    );
    CREATE INDEX IF NOT EXISTS idx_chat_sessions_user_id ON chat_sessions(user_id);
  `);
  dbInitialized = true;
  console.log("✅ Database initialized (chat_sessions table ready)");
}

const app = new Hono();

// CORS
const allowedOrigins = (
  process.env.ALLOWED_ORIGINS || "http://localhost:3000,http://127.0.0.1:3000"
)
  .split(",")
  .map((s) => s.trim())
  .filter(Boolean);

app.use(
  "/*",
  cors({
    origin: allowedOrigins,
    allowHeaders: ["Content-Type", "Authorization", "X-Session-Id"],
    allowMethods: ["POST", "GET", "OPTIONS"],
  })
);

const clerkPublishableKey = process.env.CLERK_PUBLISHABLE_KEY;
const clerkFrontendApi = clerkPublishableKey
  ? Buffer.from(
      clerkPublishableKey.split("_")[2] ?? "",
      "base64"
    )
      .toString("utf8")
      .replace(/\$$/, "")
  : "";

async function renderChatPage(c: any) {
  if (!clerkPublishableKey || !clerkFrontendApi) {
    return c.text("A valid CLERK_PUBLISHABLE_KEY is required in .env", 500);
  }

  const html = await readFile("./src/web/chat.html", "utf8");
  return c.html(
    html
      .replaceAll("__CLERK_PUBLISHABLE_KEY__", clerkPublishableKey)
      .replaceAll("__CLERK_FRONTEND_API__", clerkFrontendApi)
  );
}

// Static Frontend
app.get("/", renderChatPage);
app.get("/web/chat.html", renderChatPage);
app.use("/web/*", serveStatic({ root: "./src" }));

// ---------- Clerk Auth Middleware ----------
app.use("/chat", async (c, next) => {
  const authHeader = c.req.header("Authorization");
  if (!authHeader || !authHeader.startsWith("Bearer ")) {
    return c.json({ error: "Unauthorized: Missing token" }, 401);
  }

  const token = authHeader.replace("Bearer ", "");
  const secretKey = process.env.CLERK_SECRET_KEY;

  if (!secretKey) {
    console.error("[auth] CLERK_SECRET_KEY is missing");
    return c.json({ error: "Server authentication is not configured" }, 500);
  }

  try {
    const data = await verifyToken(token, {
      secretKey,
      authorizedParties: allowedOrigins,
    });
    c.set("userId", data.sub);
    await next();
  } catch (err: any) {
    console.error("[auth] Token verification error:", err?.message || err);
    return c.json({ error: "Unauthorized" }, 401);
  }
});

// ---------- Sessions Endpoints ----------
app.get("/sessions", async (c) => {
  const authHeader = c.req.header("Authorization");
  if (!authHeader || !authHeader.startsWith("Bearer ")) {
    return c.json({ error: "Unauthorized" }, 401);
  }
  const token = authHeader.replace("Bearer ", "");
  const secretKey = process.env.CLERK_SECRET_KEY!;
  let userId: string;
  try {
    const data = await verifyToken(token, {
      secretKey,
      authorizedParties: allowedOrigins,
    });
    userId = data.sub;
  } catch {
    return c.json({ error: "Unauthorized" }, 401);
  }

  await ensureDb();
  const result = await pool.query(
    `SELECT id, title, updated_at FROM chat_sessions WHERE user_id = $1 ORDER BY updated_at DESC`,
    [userId]
  );
  return c.json(result.rows);
});

app.get("/sessions/:id", async (c) => {
  const authHeader = c.req.header("Authorization");
  if (!authHeader || !authHeader.startsWith("Bearer ")) {
    return c.json({ error: "Unauthorized" }, 401);
  }
  const token = authHeader.replace("Bearer ", "");
  const secretKey = process.env.CLERK_SECRET_KEY!;
  let userId: string;
  try {
    const data = await verifyToken(token, {
      secretKey,
      authorizedParties: allowedOrigins,
    });
    userId = data.sub;
  } catch {
    return c.json({ error: "Unauthorized" }, 401);
  }

  await ensureDb();
  const sessionId = c.req.param("id");
  const result = await pool.query(
    `SELECT messages FROM chat_sessions WHERE id = $1 AND user_id = $2`,
    [sessionId, userId]
  );
  if (result.rows.length === 0) return c.json({ error: "Not found" }, 404);
  return c.json({ messages: result.rows[0].messages });
});

// ---------- File Parsing ----------
async function extractTextContent(file: File): Promise<string> {
  const type = file.type.toLowerCase();
  const name = file.name.toLowerCase();
  const MAX_CHARS = 6000;

  try {
    if (type === "text/plain" || name.endsWith(".txt")) {
      const text = await file.text();
      return text.length > MAX_CHARS
        ? text.slice(0, MAX_CHARS) + "\n... (truncated)"
        : text;
    }

    if (type === "application/pdf" || name.endsWith(".pdf")) {
      const buffer = Buffer.from(await file.arrayBuffer());
      let text = "";

      if (typeof pdfParseModule === "function") {
        const data = await pdfParseModule(buffer);
        text = data.text || "";
      } else if (
        pdfParseModule &&
        typeof pdfParseModule.PDFParse === "function"
      ) {
        const parser = new pdfParseModule.PDFParse({ data: buffer });
        try {
          const result = await parser.getText();
          text = result.text || "";
        } finally {
          if (typeof parser.destroy === "function") await parser.destroy();
        }
      } else if (
        pdfParseModule &&
        typeof pdfParseModule.default === "function"
      ) {
        const data = await pdfParseModule.default(buffer);
        text = data.text || "";
      }

      if (!text) return "(PDF-ൽ നിന്ന് ടെക്സ്റ്റ് കണ്ടെത്തിയില്ല)";
      return text.length > MAX_CHARS
        ? text.slice(0, MAX_CHARS) + "\n... (truncated)"
        : text;
    }

    return `(Binary file: ${file.name}, ${file.type}, ${Math.round(
      file.size / 1024
    )} KB — content not extractable)`;
  } catch (err: any) {
    console.error(`Error parsing ${file.name}:`, err);
    return `(Error extracting content from ${file.name}: ${err.message})`;
  }
}

// ---------- Gemini Vision ----------
async function describeImageWithGemini(
  imageParts: any[],
  userQuestion: string
): Promise<string> {
  try {
    const result = await generateText({
      model: google("gemini-3.8-flash"),
      messages: [
        {
          role: "user",
          content: [
            {
              type: "text",
              text: userQuestion || "Describe this image in detail.",
            },
            ...imageParts,
          ],
        },
      ],
    });
    return result.text || "(Gemini-യിൽ നിന്ന് വിവരണം ലഭിച്ചില്ല)";
  } catch (err: any) {
    console.error("[Gemini Vision error]", err);
    return `(Image analysis failed: ${err.message})`;
  }
}

// ---------- Chat Endpoint ----------
app.post("/chat", async (c) => {
  await ensureDb();

  const startTime = Date.now();
  let messages: any[] = [];
  const imageParts: any[] = [];
  let attachmentSection = "";

  const userId = c.get("userId");
  const sessionId = c.req.header("X-Session-Id") || `session_${Date.now()}`;
  console.log(`[chat] request from user: ${userId}, session: ${sessionId}`);

  const contentType = c.req.header("content-type") || "";

  if (contentType.includes("multipart/form-data")) {
    const formData = await c.req.formData();
    const rawMessages = formData.get("messages") as string;
    messages = JSON.parse(rawMessages || "[]");

    const files = formData.getAll("files") as File[];

    for (const file of files) {
      const type = file.type.toLowerCase();
      const name = file.name.toLowerCase();

      if (
        type.startsWith("image/") ||
        /\.(jpg|jpeg|png|webp|gif)$/i.test(name)
      ) {
        const buffer = Buffer.from(await file.arrayBuffer());
        const base64 = buffer.toString("base64");
        const mime = type || "image/jpeg";
        imageParts.push({
          type: "file",
          data: `data:${mime};base64,${base64}`,
          mediaType: mime,
        });
      } else {
        const content = await extractTextContent(file);
        attachmentSection += `\n\n--- File: ${file.name} (${
          file.type || "unknown"
        }, ${Math.round(file.size / 1024)} KB) ---\n${content}\n--- End of ${
          file.name
        } ---`;
      }
    }
  } else {
    const body = await c.req.json<{
      messages: { role: "user" | "assistant" | "system"; content: string }[];
    }>();
    messages = body.messages;
  }

  if (!process.env.DEEPSEEK_API_KEY) {
    return c.json({ error: "DEEPSEEK_API_KEY is missing in .env" }, 500);
  }
  if (imageParts.length > 0 && !process.env.GOOGLE_GENERATIVE_AI_API_KEY) {
    return c.json(
      { error: "GOOGLE_GENERATIVE_AI_API_KEY is missing in .env" },
      500
    );
  }

  // STEP 1: Image -> Gemini
  if (imageParts.length > 0 && messages.length > 0) {
    const last = messages[messages.length - 1];
    const userQuestion =
      typeof last.content === "string" ? last.content : "";

    console.log(`[chat] Image detected — asking Gemini to describe...`);
    const imageDescription = await describeImageWithGemini(
      imageParts,
      userQuestion
    );
    console.log(
      `[chat] Gemini description: ${imageDescription.slice(0, 100)}...`
    );

    attachmentSection += `\n\n--- Image Analysis (from Gemini Vision) ---\n${imageDescription}\n--- End of Image Analysis ---`;
    last.content = `${userQuestion}\n\nAttached image analysis:\n${attachmentSection}\n\n(Use this image description to answer the user's question.)`;
  } else if (attachmentSection && messages.length > 0) {
    const last = messages[messages.length - 1];
    last.content = `${last.content}\n\nAttached files:\n${attachmentSection}\n\n(Use the attached file contents above to answer the user's question.)`;
  }

  // STEP 2: DeepSeek reply
  console.log(`[chat] using model: DeepSeek (agent brain)`);

  try {
    const result = streamText({
      model: deepseek("deepseek-flash"),
      system:
        "You are a helpful assistant. Reply concisely unless asked for detail. If image analysis or file contents are attached, read them carefully and answer based on their content.",
      messages,
      onError({ error }) {
        console.error("[DeepSeek stream error]", error);
      },
    });

    return stream(c, async (s) => {
      try {
        let hasContent = false;
        for await (const chunk of result.textStream) {
          hasContent = true;
          await s.write(chunk);
        }
        if (!hasContent) {
          await s.write(
            "⚠️ മോഡലിൽ നിന്ന് ശൂന്യമായ പ്രതികരണം ലഭിച്ചു. വീണ്ടും ശ്രമിക്കുക."
          );
        }
        console.log(`[chat] finished in ${Date.now() - startTime}ms`);

        // Save to DB after stream completes
        try {
          const title = messages[0]?.content?.slice(0, 50) || "New Chat";
          await pool.query(
            `INSERT INTO chat_sessions (id, user_id, title, messages, updated_at)
             VALUES ($1, $2, $3, $4, NOW())
             ON CONFLICT (id) DO UPDATE SET
               messages = $4,
               updated_at = NOW()`,
            [sessionId, userId, title, JSON.stringify(messages)]
          );
        } catch (dbErr: any) {
          console.error(
            "[db] Failed to save session:",
            dbErr?.message || dbErr
          );
        }
      } catch (streamErr: any) {
        console.error("[chat] stream error:", streamErr);
        await s.write(
          `\n⚠️ Stream error: ${streamErr.message || streamErr}`
        );
      }
    });
  } catch (err: any) {
    console.error("[chat] error:", err);
    return c.json({ error: err.message || "Unknown error" }, 500);
  }
});

// ---------- Export for Vercel ----------
export default app;