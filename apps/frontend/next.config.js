/** @type {import('next').NextConfig} */
const nextConfig = {
  reactStrictMode: true,
  async redirects() {
    return [{ source: '/forge-hub/index.html', destination: '/forge-hub', permanent: false }];
  },
  experimental: {
    typedRoutes: true
  }
};

module.exports = nextConfig;

