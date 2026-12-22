import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig(({ command }) => ({
  plugins: [react()],
  // GitHub Pages serves under /ai-infra-lexicon/ in production; dev uses /
  base: command === 'build' ? '/ai-infra-lexicon/' : '/',
  build: {
    outDir: 'dist',
    sourcemap: false,
  },
}));
