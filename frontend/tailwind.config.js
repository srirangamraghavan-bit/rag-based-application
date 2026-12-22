/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        klh: {
          navy: '#0D1B34',
          navyLight: '#16294D',
          navySoft: '#1E3560',
          crimson: '#9B1C2E',
          crimsonDark: '#7C1625',
          gold: '#C9963B',
          slate: '#F6F8FB',
        },
      },
      fontFamily: {
        sans: ['Inter', 'system-ui', '-apple-system', 'BlinkMacSystemFont', 'Segoe UI', 'sans-serif'],
      },
      boxShadow: {
        card: '0 1px 3px rgba(13, 27, 52, 0.06), 0 6px 20px rgba(13, 27, 52, 0.04)',
      },
    },
  },
  plugins: [],
}
