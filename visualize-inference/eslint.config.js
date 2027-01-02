import tsParser from '@typescript-eslint/parser'
import reactHooks from 'eslint-plugin-react-hooks'
import reactYouMightNotNeedAnEffect from 'eslint-plugin-react-you-might-not-need-an-effect'

/**
 * Surgical ESLint config focused strictly on React Hooks & Effect static analysis
 * (formatting, general JS/TS rules, and complexity are handled by Biome).
 *
 * - `eslint-plugin-react-you-might-not-need-an-effect` (strict): detects all 9
 *   "You Might Not Need an Effect" anti-patterns (derived state, prop-change
 *   resets, chained setStates, event handlers in effects, etc.).
 * - `eslint-plugin-react-hooks` v7 (React Compiler diagnostics): enforces
 *   `set-state-in-effect`, `refs`, `purity`, `immutability`, and hook rules.
 */
export default [
  {
    ignores: ['dist/**', 'node_modules/**', 'index.html'],
  },
  {
    files: ['src/**/*.{ts,tsx}'],
    languageOptions: {
      parser: tsParser,
      parserOptions: {
        ecmaVersion: 'latest',
        sourceType: 'module',
        ecmaFeatures: { jsx: true },
      },
    },
    plugins: {
      'react-hooks': reactHooks,
      'react-you-might-not-need-an-effect': reactYouMightNotNeedAnEffect,
    },
    rules: {
      ...reactHooks.configs.flat.recommended.rules,
      ...reactYouMightNotNeedAnEffect.configs.strict.rules,
    },
  },
]
