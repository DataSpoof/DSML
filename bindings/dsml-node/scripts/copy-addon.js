// Copy the cargo build output to ./dsml.node (the file name Node loads).
const fs = require('fs');
const path = require('path');
const dir = path.join(__dirname, '..', 'target', 'release');
const name = { win32: 'dsml_node.dll', darwin: 'libdsml_node.dylib' }[process.platform] || 'libdsml_node.so';
fs.copyFileSync(path.join(dir, name), path.join(__dirname, '..', 'dsml.node'));
console.log('wrote dsml.node');
