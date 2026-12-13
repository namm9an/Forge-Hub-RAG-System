/** @type {import('tailwindcss').Config} */
module.exports = {
  content: ['./app/forge-hub/**/*.tsx', './components/ui/**/*.tsx'],
  corePlugins: { preflight: false },
  theme: {
    extend: {
      colors: { background: 'var(--paper)', foreground: 'var(--ink)', accent: 'var(--coral)' },
    },
  },
};
