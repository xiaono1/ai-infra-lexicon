import { execSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';

const distDir = path.resolve('dist');
if (!fs.existsSync(distDir)) {
  throw new Error('dist/ not found. Run `npm run build` first.');
}

// Disable Jekyll processing on GitHub Pages
fs.writeFileSync(path.join(distDir, '.nojekyll'), '');

const remoteUrl = execSync('git config --get remote.origin.url', { encoding: 'utf8' }).trim();
const tempGit = path.join(distDir, '.git');
if (fs.existsSync(tempGit)) {
  fs.rmSync(tempGit, { recursive: true, force: true });
}

const run = (cmd) => execSync(cmd, { cwd: distDir, stdio: 'inherit' });

run('git init -b gh-pages');
run('git add -A');
run('git commit -m "deploy: publish AI Infra Lexicon to GitHub Pages"');
run(`git push -f "${remoteUrl}" gh-pages`);

fs.rmSync(tempGit, { recursive: true, force: true });
console.log('\nDeployed dist/ to branch gh-pages successfully.');
