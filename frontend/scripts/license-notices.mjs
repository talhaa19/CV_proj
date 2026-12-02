import fs from "node:fs";
import path from "node:path";
const lock = JSON.parse(fs.readFileSync("package-lock.json", "utf8"));
let out =
  "# Third-party notices\n\nThis frontend uses the installed packages below. Original license texts are reproduced where supplied by the npm distribution. Build and test dependencies retain their notices in node_modules and the lockfile.\n\n## Design and scientific references\n\n- OHIF/Viewers (MIT): https://github.com/OHIF/Viewers . Viewer layout and segmentation screenshots were inspected for workflow reference. No OHIF application source is bundled. Source reference: extensions/default/src/ViewerLayout/index.tsx.\n- shadcn/ui (MIT): https://ui.shadcn.com/blocks . Sidebar and table composition patterns were consulted. No template application was copied. Accessible dialog implementation uses Radix primitives.\n- User-supplied Altis Labs, Arterys and Medilens screenshots inform editorial hierarchy and restrained medical presentation; their images, logos and site code are not distributed.\n- MONAI pretrained SegResNet, MSD Task01, Myronenko 2018, and M3AE are research references belonging to the existing backend. Their provenance, licenses and checkpoint overlap disclosure are retained in repository docs/research and exposed system metadata. This frontend adds no scientific results.\n\n## Runtime package licenses\n\n";
for (const [location, entry] of Object.entries(lock.packages)) {
  if (!location || entry.dev) continue;
  const directory = path.resolve(location);
  if (!fs.existsSync(directory)) continue;
  const meta = JSON.parse(
    fs.readFileSync(path.join(directory, "package.json"), "utf8"),
  );
  const names = fs
    .readdirSync(directory)
    .filter(
      (n) =>
        /^(licen[sc]e|copying|notice|ofl)(\.|$)/i.test(n) &&
        fs.statSync(path.join(directory, n)).isFile(),
    );
  out += `### ${meta.name} ${meta.version}\n\nLicense: ${meta.license || entry.license || "See package distribution"}.\n\n`;
  for (const name of names) {
    out += `Original ${name}:\n\n\`\`\`text\n${fs.readFileSync(path.join(directory, name), "utf8")}\n\`\`\`\n\n`;
  }
}
const existing = fs.existsSync("THIRD_PARTY_NOTICES.md")
  ? fs.readFileSync("THIRD_PARTY_NOTICES.md", "utf8")
  : "";
const marker = "## Supplied visual kit and medical derivatives";
const supplied = existing.includes(marker)
  ? marker + existing.split(marker)[1].split("## Runtime package licenses")[0]
  : null;
if (supplied)
  out = out.replace(
    "## Runtime package licenses",
    supplied + "## Runtime package licenses",
  );
fs.writeFileSync("THIRD_PARTY_NOTICES.md", out.trimEnd() + "\n");
