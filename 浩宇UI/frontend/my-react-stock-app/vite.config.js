import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import tailwindcss from '@tailwindcss/vite'

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    proxy: {
      // 前端請求 /api/xxx 將被代理到 FastAPI http://127.0.0.1:8000/xxx
      '/api': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true,
        // 把路徑開頭的 /api 移除，變成後端實際的路徑
        rewrite: (path) => path.replace(/^\/api/, ''),
      },
    },
  },
});
