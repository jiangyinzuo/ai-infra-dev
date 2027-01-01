import { existsSync, readFileSync, renameSync } from 'node:fs'
import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import { viteSingleFile } from 'vite-plugin-singlefile'

const RUNTIME_LICENSE_PKGS = [
  'react',
  'react-dom',
  'scheduler',
  'katex',
  'highlight.js',
  'marked',
  'valibot',
  '@floating-ui/dom',
]

function readPackageLicense(pkg: string): string {
  for (const name of ['LICENSE', 'LICENSE.md', 'LICENSE.txt']) {
    const file = `node_modules/${pkg}/${name}`
    if (existsSync(file)) return `${pkg}\n${readFileSync(file, 'utf8')}`
  }
  throw new Error(`Missing LICENSE file for ${pkg}`)
}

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
        const licenses = RUNTIME_LICENSE_PKGS.map(readPackageLicense)
        return html.replace('</body>', `<!--\n${licenses.join('\n')}\n-->\n</body>`)
      },
      // 源码入口为 src/index.html，构建成功后再更新离线页面。
      writeBundle() {
        renameSync('dist/index.html','index.html')
      },
    },
  ],
})
