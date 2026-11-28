// Builds the single-file artifact from index.html:
//  - drops the DEV-ONLY blocks (doctype/html/head/body; the artifact host adds its own skeleton)
//  - inlines <link data-inline> stylesheets and <script data-inline> scripts
// Outputs dist/particle-water.html (artifact body) and dist/preview.html (standalone, for local checks).
const fs = require('fs');
const path = require('path');
const root = path.resolve(__dirname, '..');
const read = (p) => fs.readFileSync(path.join(root, p), 'utf8');

let html = read('index.html');
html = html.replace(/<!-- DEV-ONLY:START -->[\s\S]*?<!-- DEV-ONLY:END -->/g, '');
html = html.replace(/<link rel="stylesheet" href="([^"]+)" data-inline>/g, (_, href) =>
  '<style>\n' + read(href).trim() + '\n</style>');
html = html.replace(/<script src="([^"]+)" data-inline><\/script>/g, (_, src) =>
  '<script>\n' + read(src).trim().replace(/<\/script/gi, '<\\/script') + '\n</script>');
html = html.trim() + '\n';

if (/data-inline/.test(html)) throw new Error('un-inlined asset left in output');
if (!/^<title>/.test(html)) throw new Error('artifact must start with <title>');

fs.mkdirSync(path.join(root, 'dist'), { recursive: true });
fs.writeFileSync(path.join(root, 'dist', 'particle-water.html'), html);
const preview = '<!doctype html>\n<html lang="zh-CN">\n<head>\n<meta charset="utf-8">\n' +
  '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n' +
  '<style>:root{color-scheme:light;padding-top:env(safe-area-inset-top);padding-bottom:env(safe-area-inset-bottom)}body{margin:0;font:14px system-ui,sans-serif}img{max-width:100%}[hidden]{display:none!important}</style>\n' +
  '</head>\n<body>\n' + html + '</body>\n</html>\n';
fs.writeFileSync(path.join(root, 'dist', 'preview.html'), preview);
console.log('dist/particle-water.html', (Buffer.byteLength(html) / 1024).toFixed(1) + ' KB');
