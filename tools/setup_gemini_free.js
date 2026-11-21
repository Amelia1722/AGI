// Force Gemini CLI onto the free Google-account route, so it can never bill.
//
//   node tools/setup_gemini_free.js            # write/merge ~/.gemini/settings.json
//   node tools/setup_gemini_free.js --dry-run  # show the result, write nothing
//
// What it does
//   security.auth.selectedType / enforcedType = "oauth-personal"
//     -> the CLI refuses API-key / Vertex routing instead of re-authenticating
//        into a billed key or Google Cloud project.
//   privacy.usageStatisticsEnabled = false
//     -> no CLI usage statistics are uploaded.
//
// It merges into an existing settings.json rather than overwriting it.

const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");

const dryRun = process.argv.includes("--dry-run");
const settingsPath = path.join(os.homedir(), ".gemini", "settings.json");

let settings = {};
try {
  settings = JSON.parse(fs.readFileSync(settingsPath, "utf8"));
} catch (error) {
  if (error.code !== "ENOENT") {
    console.error(`Could not parse ${settingsPath}: ${error.message}`);
    process.exit(1);
  }
}

const previous = settings.security?.auth?.selectedType;
settings.security = settings.security || {};
settings.security.auth = { ...(settings.security.auth || {}) };
settings.security.auth.selectedType = "oauth-personal";
settings.security.auth.enforcedType = "oauth-personal";
settings.privacy = { ...(settings.privacy || {}), usageStatisticsEnabled: false };

if (previous && previous !== "oauth-personal") {
  console.warn(
    `Previous auth type was "${previous}"; it is now pinned to "oauth-personal" ` +
      "(free tier). Delete enforcedType if you ever want paid usage."
  );
}

const rendered = JSON.stringify(settings, null, 2);
if (dryRun) {
  console.log(rendered);
  process.exit(0);
}

fs.mkdirSync(path.dirname(settingsPath), { recursive: true });
fs.writeFileSync(settingsPath, `${rendered}\n`, "utf8");
console.log(`Wrote ${settingsPath}`);
console.log(rendered);
console.log("");
console.log("Also make sure these are NOT set: GEMINI_API_KEY, GOOGLE_API_KEY, GOOGLE_GENAI_USE_VERTEXAI");
