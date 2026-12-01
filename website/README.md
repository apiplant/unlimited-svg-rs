# unlimited-svg-rs website

Static Solid 2 marketing and documentation site for Unlimited-SVG-RS. It uses Vite and deploys to Cloudflare Pages.

Development:
    pnpm install --frozen-lockfile
    pnpm dev       # http://127.0.0.1:5275
    pnpm build     # static output in dist/
    pnpm check     # TypeScript only

## Cloudflare Pages

Connect the Git repository to a Cloudflare Pages project. Configure the project with:

- Root directory: website
- Build command: pnpm install --frozen-lockfile && pnpm build
- Build output directory: dist
- Production branch: main

Cloudflare Pages will publish each push to the production branch. The site has a real /docs/ HTML entry, and the SPA fallback in wrangler.jsonc keeps direct section links working.

For a manual deploy, run pnpm exec wrangler pages deploy dist --project-name unlimited-svg-rs-website.
