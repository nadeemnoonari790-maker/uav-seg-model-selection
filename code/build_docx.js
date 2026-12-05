// Build an Elsevier-style manuscript (.docx) from a lightweight markdown file.
// Supported: # title, ## / ### / #### headings, paragraphs, **bold**, *italic*, $inline math$ (italic),
// $$display math$$ (centred italic), "* " bullets, "1. " numbered items, pipe tables (preceded by "Table N. caption" line),
// figures "![Fig. N. caption](path)", citations [key; key2] -> numbered [1,2] in order of first appearance,
// "{{PAGEBREAK}}" for page breaks. References are appended from references.json.
// Usage: node build_docx.js paper.md references.json out.docx
const fs = require('fs');
const path = require('path');
const { Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType, Table, TableRow, TableCell, WidthType, BorderStyle,
        ImageRun, LevelFormat, PageNumber, Footer, ShadingType, PageBreak, LineRuleType } = require('docx');

const [, , mdPath, refPath, outPath] = process.argv;
const md = fs.readFileSync(mdPath, 'utf8');
const REF = JSON.parse(fs.readFileSync(refPath, 'utf8'));
const baseDir = path.dirname(mdPath);
const FONT = 'Times New Roman', SZ = 24; // 12 pt body
const order = []; // citation keys in order of first appearance

function cite(keys) {
  const nums = keys.map(k => { k = k.trim(); if (!REF[k]) throw new Error('Unknown reference key: ' + k); if (!order.includes(k)) order.push(k); return order.indexOf(k) + 1; });
  nums.sort((a, b) => a - b);
  // compress ranges 3,4,5 -> 3-5
  const out = []; let i = 0;
  while (i < nums.length) { let j = i; while (j + 1 < nums.length && nums[j + 1] === nums[j] + 1) j++; out.push(j - i >= 2 ? `${nums[i]}–${nums[j]}` : nums.slice(i, j + 1).join(', ')); i = j + 1; }
  return '[' + out.join(', ') + ']';
}

// inline parser -> TextRun[]
function runs(text, base = {}) {
  text = text.replace(/\[([a-z0-9_]+(?:;\s*[a-z0-9_]+)*)\]/gi, (m, g) => REF[g.split(';')[0].trim()] ? cite(g.split(';')) : m);
  const out = []; const re = /(\*\*[^*]+\*\*|\*[^*\s][^*]*\*|\$[^$]+\$|\^[^^]+\^|~[^~]+~)/g; let last = 0, m;
  while ((m = re.exec(text))) {
    if (m.index > last) out.push(new TextRun({ text: text.slice(last, m.index), font: FONT, size: SZ, ...base }));
    const t = m[0];
    if (t.startsWith('**')) out.push(...runs(t.slice(2, -2), { ...base, bold: true }));
    else if (t.startsWith('$')) out.push(new TextRun({ text: mathText(t.slice(1, -1)), font: FONT, size: SZ, italics: true, ...base }));
    else if (t.startsWith('^')) out.push(new TextRun({ text: t.slice(1, -1), font: FONT, size: SZ, superScript: true, ...base }));
    else if (t.startsWith('~')) out.push(new TextRun({ text: t.slice(1, -1), font: FONT, size: SZ, subScript: true, ...base }));
    else out.push(...runs(t.slice(1, -1), { ...base, italics: true }));
    last = m.index + t.length;
  }
  if (last < text.length) out.push(new TextRun({ text: text.slice(last), font: FONT, size: SZ, ...base }));
  return out;
}
function mathText(s) {
  return s.replace(/\\max_j/g, 'max_j').replace(/\\arg\\max_j/g, 'argmax_j').replace(/\\bar\{([^}]+)\}/g, '$1̄').replace(/\\hat\{([^}]+)\}/g, '$1̂')
    .replace(/\\mathrm\{([^}]+)\}/g, '$1').replace(/\\frac\{([^}]+)\}\{([^}]+)\}/g, '($1)/($2)').replace(/\\sqrt\{([^}]+)\}/g, '√$1')
    .replace(/\\left|\\right/g, '').replace(/\\,/g, ' ').replace(/\\mu/g, 'μ').replace(/\\sigma/g, 'σ').replace(/\\alpha/g, 'α').replace(/\\beta/g, 'β')
    .replace(/\\gamma/g, 'γ').replace(/\\tau/g, 'τ').replace(/_\{([^}]+)\}/g, '_$1').replace(/[{}]/g, '').replace(/\\/g, '');
}
const P = (children, opt = {}) => new Paragraph({ children, spacing: { after: 120, line: 360, lineRule: LineRuleType.AUTO }, alignment: AlignmentType.JUSTIFIED, ...opt });

const children = [];
const lines = md.split('\n'); let i = 0; let figN = 0;
const border = { style: BorderStyle.SINGLE, size: 4, color: '000000' }, none = { style: BorderStyle.NONE, size: 0, color: 'FFFFFF' };
while (i < lines.length) {
  let L = lines[i];
  if (!L.trim()) { i++; continue; }
  if (L.trim() === '{{PAGEBREAK}}') { children.push(new Paragraph({ children: [new PageBreak()] })); i++; continue; }
  let h;
  if ((h = L.match(/^# (.*)/))) { children.push(new Paragraph({ heading: HeadingLevel.TITLE, alignment: AlignmentType.CENTER, spacing: { after: 240 }, children: runs(h[1], { bold: true, size: 32 }) })); i++; continue; }
  if ((h = L.match(/^## (.*)/))) { children.push(new Paragraph({ heading: HeadingLevel.HEADING_1, spacing: { before: 280, after: 120 }, keepNext: true, children: runs(h[1], { bold: true, size: 26 }) })); i++; continue; }
  if ((h = L.match(/^### (.*)/))) { children.push(new Paragraph({ heading: HeadingLevel.HEADING_2, spacing: { before: 200, after: 100 }, keepNext: true, children: runs(h[1], { bold: true, italics: true, size: 24 }) })); i++; continue; }
  if ((h = L.match(/^#### (.*)/))) { children.push(new Paragraph({ heading: HeadingLevel.HEADING_3, spacing: { before: 160, after: 80 }, keepNext: true, children: runs(h[1], { italics: true, size: 24 }) })); i++; continue; }
  if ((h = L.match(/^\$\$(.*)\$\$\s*$/))) { children.push(P([new TextRun({ text: mathText(h[1]), font: 'Cambria Math', size: SZ, italics: true })], { alignment: AlignmentType.CENTER })); i++; continue; }
  if ((h = L.match(/^!\[(.*)\]\((.*)\)/))) {
    const img = fs.readFileSync(path.resolve(baseDir, h[2]));
    const w = img.readUInt32BE(16), hh = img.readUInt32BE(20); const W = 600, H = Math.round(W * hh / w);
    children.push(new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 120 }, children: [new ImageRun({ type: 'png', data: img, transformation: { width: W, height: H } })] }));
    children.push(P(runs(h[1], { size: 20 }), { alignment: AlignmentType.JUSTIFIED, spacing: { after: 240, line: 276 } })); i++; continue;
  }
  if (L.match(/^\* /)) { while (i < lines.length && lines[i].match(/^\* /)) { children.push(new Paragraph({ numbering: { reference: 'bul', level: 0 }, spacing: { after: 80, line: 360 }, alignment: AlignmentType.JUSTIFIED, children: runs(lines[i].slice(2)) })); i++; } continue; }
  if (L.match(/^\d+\. /)) { const ref = 'num' + i; children.__num = (children.__num || []).concat(ref); while (i < lines.length && lines[i].match(/^\d+\. /)) { children.push(new Paragraph({ numbering: { reference: ref, level: 0 }, spacing: { after: 80, line: 360 }, alignment: AlignmentType.JUSTIFIED, children: runs(lines[i].replace(/^\d+\. /, '')) })); i++; } continue; }
  if (L.match(/^Table \d+\./) && lines[i + 1] && lines[i + 1].startsWith('|')) {
    children.push(P(runs(L, { size: 20 }), { keepNext: true, spacing: { before: 200, after: 80, line: 276 } })); i++;
    const rows = []; while (i < lines.length && lines[i].startsWith('|')) { if (!lines[i].match(/^\|[\s\-:|]+\|$/)) rows.push(lines[i].split('|').slice(1, -1).map(s => s.trim())); i++; }
    const nc = rows[0].length, TW = 9360, cw = Array(nc).fill(Math.floor(TW / nc)); cw[0] = TW - cw[0] * (nc - 1) + (cw[0] - Math.floor(TW / nc)); // first col wider
    const first = Math.min(3000, Math.floor(TW * (nc > 6 ? .22 : .3))); const rest = Math.floor((TW - first) / (nc - 1)); const widths = [first, ...Array(nc - 1).fill(rest)];
    const trows = rows.map((r, ri) => new TableRow({ tableHeader: ri === 0, children: r.map((c, ci) => new TableCell({ width: { size: widths[ci], type: WidthType.DXA },
      borders: { top: ri === 0 ? border : none, bottom: (ri === 0 || ri === rows.length - 1) ? border : none, left: none, right: none },
      margins: { top: 40, bottom: 40, left: 80, right: 80 },
      children: [new Paragraph({ alignment: ci === 0 ? AlignmentType.LEFT : AlignmentType.CENTER, children: runs(c, { size: 18, bold: ri === 0 }) })] })) }));
    children.push(new Table({ width: { size: widths.reduce((a, b) => a + b, 0), type: WidthType.DXA }, columnWidths: widths, rows: trows }));
    if (lines[i] && lines[i].startsWith('Note:')) { children.push(P(runs(lines[i], { size: 18 }), { spacing: { before: 60, after: 200, line: 260 } })); i++; } else children.push(P([], { spacing: { after: 120 } }));
    continue;
  }
  // paragraph (join consecutive non-empty, non-special lines)
  let buf = L; i++;
  while (i < lines.length && lines[i].trim() && !lines[i].match(/^(#|\* |\d+\. |\||!\[|\$\$|Table \d+\.|\{\{)/)) { buf += ' ' + lines[i].trim(); i++; }
  children.push(P(runs(buf)));
}
// references
children.push(new Paragraph({ heading: HeadingLevel.HEADING_1, spacing: { before: 280, after: 120 }, children: [new TextRun({ text: 'References', bold: true, size: 26, font: FONT })] }));
order.forEach((k, n) => children.push(new Paragraph({ spacing: { after: 60, line: 276 }, indent: { left: 440, hanging: 440 }, alignment: AlignmentType.LEFT,
  children: [new TextRun({ text: `[${n + 1}] `, font: FONT, size: 20 }), new TextRun({ text: REF[k], font: FONT, size: 20 })] })));
const unused = Object.keys(REF).filter(k => !k.startsWith('_') && !order.includes(k));
const numRefs = (children.__num || []).map(r => ({ reference: r, levels: [{ level: 0, format: LevelFormat.DECIMAL, text: '%1.', alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 360 } } } }] }));
const doc = new Document({
  styles: { default: { document: { run: { font: FONT, size: SZ } } },
    paragraphStyles: [
      { id: 'Title', name: 'Title', basedOn: 'Normal', run: { font: FONT, size: 32, bold: true }, paragraph: { spacing: { before: 0, after: 240 }, keepNext: true } },
      { id: 'Heading1', name: 'Heading 1', basedOn: 'Normal', next: 'Normal', quickFormat: true, run: { font: FONT, size: 26, bold: true }, paragraph: { spacing: { before: 280, after: 120 }, keepNext: true, outlineLevel: 0 } },
      { id: 'Heading2', name: 'Heading 2', basedOn: 'Normal', next: 'Normal', quickFormat: true, run: { font: FONT, size: 24, bold: true, italics: true }, paragraph: { spacing: { before: 200, after: 100 }, keepNext: true, outlineLevel: 1 } },
      { id: 'Heading3', name: 'Heading 3', basedOn: 'Normal', next: 'Normal', quickFormat: true, run: { font: FONT, size: 24, italics: true }, paragraph: { spacing: { before: 160, after: 80 }, keepNext: true, outlineLevel: 2 } }] },
  numbering: { config: [{ reference: 'bul', levels: [{ level: 0, format: LevelFormat.BULLET, text: '•', alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 300 } } } }] }, ...numRefs] },
  sections: [{ properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1440, bottom: 1440, left: 1300, right: 1300 } }, lineNumbers: { countBy: 1, restart: 'newPage' } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 20 })] })] }) },
    children }]
});
Packer.toBuffer(doc).then(b => { fs.writeFileSync(outPath, b); console.log('wrote', outPath, 'refs cited', order.length, 'unused', unused.join(',')); });
