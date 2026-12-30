import { readFileSync, renameSync } from 'node:fs'
import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import { viteSingleFile } from 'vite-plugin-singlefile'

export default defineConfig({
  root: 'src',
  publicDir: false,
  build: { outDir: '../dist', emptyOutDir: false, modulePreload: false },
  plugins: [
    react(),
    viteSingleFile(),
    {
      name: 'offline-html',
      apply: 'build',
      transformIndexHtml(html) {
        const notice = (pkg: string) => readFileSync(`node_modules/${pkg}/LICENSE`, 'utf8')
        const licenses = ['react', 'react-dom', 'scheduler', 'katex', 'highlight.js'].map(pkg => pkg + '\n' + notice(pkg))
        return html.replace('</body>', `<!--\n${licenses.join('\n')}\n-->\n</body>`)
      },
      // 源码入口为 src/index.html，构建成功后再更新离线页面。
      writeBundle() {
        renameSync('dist/index.html','index.html')
      },
    },
  ],
})
