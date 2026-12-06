import { createRequire } from "node:module";

const require = createRequire(import.meta.url);

export function loadPlaywright() {
  // my-skills: thử playwright cạnh script, rồi trong thư mục đang chạy (dự án clone).
  const requirers = [require, createRequire(`${process.cwd()}/`)];
  for (const req of requirers) {
    try {
      return req("playwright");
    } catch {
      // Try next location.
    }
  }
  throw new Error("Playwright not found. Run `npm install -D playwright` in the clone project, or install the Browser skill dependencies.");
}

export async function launchChromium(chromium) {
  try {
    return await chromium.launch({ headless: true });
  } catch (firstError) {
    try {
      return await chromium.launch({ headless: true, channel: "chrome" });
    } catch {
      throw firstError;
    }
  }
}
