import assert from 'node:assert/strict'
import { existsSync, readFileSync } from 'node:fs'
import { extname, join, resolve, sep } from 'node:path'
import { test } from 'node:test'
import worker, { type Env } from '../worker'

const ROOT = resolve(import.meta.dirname, '..')
const PUBLIC_ORIGIN = 'https://ai-pose-gallery.anhao.app'

const MIME: Record<string, string> = {
  '.json': 'application/json; charset=utf-8',
  '.webp': 'image/webp',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.png': 'image/png',
}

function createDiskEnv(): Env {
  return {
    ASSETS: {
      async fetch(request: Request): Promise<Response> {
        const pathname = decodeURIComponent(new URL(request.url).pathname).replace(/^\/+/, '')
        const full = resolve(ROOT, pathname)
        if (!full.startsWith(ROOT + sep) || !existsSync(full)) {
          return new Response('Not Found', { status: 404 })
        }
        const bytes = readFileSync(full)
        return new Response(bytes, {
          status: 200,
          headers: { 'Content-Type': MIME[extname(full).toLowerCase()] || 'application/octet-stream' },
        })
      },
    },
  }
}

const sharedEnv = createDiskEnv()

async function rpc(
  body: unknown,
  opts?: { path?: string; headers?: Record<string, string>; env?: Env },
): Promise<{ status: number; headers: Headers; json: any }> {
  const path = opts?.path || '/mcp'
  const res = await worker.fetch(
    new Request(`${PUBLIC_ORIGIN}${path}`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Accept: 'application/json, text/event-stream',
        ...(opts?.headers || {}),
      },
      body: typeof body === 'string' ? body : JSON.stringify(body),
    }),
    opts?.env || sharedEnv,
  )
  const text = await res.text()
  return {
    status: res.status,
    headers: res.headers,
    json: text ? JSON.parse(text) : null,
  }
}

async function callTool(name: string, args: Record<string, unknown> = {}) {
  const res = await rpc({
    jsonrpc: '2.0',
    id: 1,
    method: 'tools/call',
    params: { name, arguments: args },
  })
  assert.equal(res.status, 200)
  assert.equal(res.json.error, undefined)
  return res.json.result as {
    isError?: boolean
    content: Array<{ type: 'text'; text: string } | { type: 'image'; data: string; mimeType: string }>
  }
}

test('MCP Streamable HTTP methods: OPTIONS, GET discovery, GET SSE 405, DELETE, invalid JSON & oversized body', async () => {
  const optRes = await worker.fetch(new Request(`${PUBLIC_ORIGIN}/mcp`, { method: 'OPTIONS' }), sharedEnv)
  assert.equal(optRes.status, 204)
  assert.equal(optRes.headers.get('access-control-allow-origin'), '*')

  const delRes = await worker.fetch(new Request(`${PUBLIC_ORIGIN}/mcp`, { method: 'DELETE' }), sharedEnv)
  assert.equal(delRes.status, 204)

  const sseRes = await worker.fetch(
    new Request(`${PUBLIC_ORIGIN}/mcp`, { method: 'GET', headers: { Accept: 'text/event-stream' } }),
    sharedEnv,
  )
  assert.equal(sseRes.status, 405)
  assert.match(sseRes.headers.get('allow') || '', /POST/)

  const infoRes = await worker.fetch(
    new Request(`${PUBLIC_ORIGIN}/api/mcp`, { method: 'GET', headers: { Accept: 'application/json' } }),
    sharedEnv,
  )
  assert.equal(infoRes.status, 200)
  const info = (await infoRes.json()) as any
  assert.equal(info.name, 'ai-pose-gallery-mcp')
  assert.equal(info.endpoint, `${PUBLIC_ORIGIN}/mcp`)
  assert.equal(info.tools.length, 8)

  const badJson = await rpc('{broken json')
  assert.equal(badJson.status, 400)
  assert.equal(badJson.json.error.code, -32700)

  const huge = await rpc('a'.repeat(300 * 1024))
  assert.equal(huge.status, 413)
})

test('MCP handshake, protocol version negotiation, notifications, ping, batch, and tool/resource/prompt listing', async () => {
  const init = await rpc({
    jsonrpc: '2.0',
    id: 1,
    method: 'initialize',
    params: { protocolVersion: '2025-11-25', capabilities: {}, clientInfo: { name: 'test', version: '0.1' } },
  })
  assert.equal(init.status, 200)
  assert.equal(init.json.result.protocolVersion, '2025-11-25')
  assert.equal(init.headers.get('mcp-protocol-version'), '2025-11-25')
  assert.equal(init.json.result.serverInfo.name, 'ai-pose-gallery-mcp')

  const notif = await rpc({ jsonrpc: '2.0', method: 'notifications/initialized' })
  assert.equal(notif.status, 202)
  assert.equal(notif.json, null)

  const batch = await rpc([
    { jsonrpc: '2.0', id: 'a', method: 'ping' },
    { jsonrpc: '2.0', id: 'b', method: 'tools/list' },
    { jsonrpc: '2.0', id: 'c', method: 'unknown/method' },
  ])
  assert.equal(batch.status, 200)
  assert.equal(batch.json.length, 3)
  assert.deepEqual(batch.json[0].result, {})
  assert.equal(batch.json[1].result.tools.length, 8)
  assert.equal(batch.json[1].result.tools[0].annotations.readOnlyHint, true)
  assert.equal(batch.json[2].error.code, -32601)
})

test('get_gallery_stats returns accurate counts across all 4 galleries', async () => {
  const result = await callTool('get_gallery_stats')
  assert.equal(result.isError, undefined)
  const data = JSON.parse((result.content[0] as { type: 'text'; text: string }).text)
  assert.equal(data.totals.characters, 1000)
  assert.equal(data.totals.poses_total, 1439)
  assert.equal(data.totals.costumes_total, 3224)
  assert.equal(data.totals.portraits, 1499)
  assert.equal(data.sfw_default, true)
  assert.ok(data.character_categories.length >= 13)
  assert.ok(data.totals.poses_sfw < data.totals.poses_total)
})

test('search_characters supports bilingual search, filters, limit clamp, and visual WebP thumbnail previews', async () => {
  const zhRes = await callTool('search_characters', { query: '旗袍', limit: 3 })
  const zhData = JSON.parse((zhRes.content[0] as { type: 'text'; text: string }).text)
  assert.ok(zhData.total_matched > 0)
  assert.ok(zhData.returned <= 3)
  assert.match(zhData.items[0].image_url, /^https:\/\/ai-pose-gallery\.anhao\.app\/img\/character\//)

  const enRes = await callTool('search_characters', { query: 'swimsuit', limit: 10, include_preview: true })
  const enData = JSON.parse((enRes.content[0] as { type: 'text'; text: string }).text)
  assert.ok(enData.total_matched > 0)
  // Visual preview blocks must be capped at 4 even when limit=10
  const images = enRes.content.filter((c) => c.type === 'image')
  assert.ok(images.length >= 1 && images.length <= 4)
  assert.equal(images[0].type, 'image')
  assert.equal((images[0] as { mimeType: string }).mimeType, 'image/webp')
})

test('search_poses enforces SFW by default, supports English queries and depth map mode', async () => {
  const sfwRes = await callTool('search_poses', { query: 'sitting', use_depth: true, limit: 10 })
  const sfwData = JSON.parse((sfwRes.content[0] as { type: 'text'; text: string }).text)
  assert.equal(sfwData.sfw_filtered, true)
  assert.ok(sfwData.total_matched > 0)
  assert.ok(sfwData.items.every((p: any) => p.is_nsfw === false))
  assert.match(sfwData.items[0].image_url, /\/img\/depth\/.+\.webp$/)
  assert.equal(sfwData.items[0].mode, 'depth')

  const nsfwRes = await callTool('search_poses', { system: '全身单人・性感系', include_nsfw: true, limit: 2 })
  const nsfwData = JSON.parse((nsfwRes.content[0] as { type: 'text'; text: string }).text)
  assert.equal(nsfwData.sfw_filtered, false)
  assert.ok(nsfwData.total_matched > 0)
  assert.equal(nsfwData.items[0].is_nsfw, true)
})

test('search_costumes and search_portraits enforce SFW, filter sources, and include attribution', async () => {
  const shiseiRes = await callTool('search_costumes', { source: 'shisei', limit: 3 })
  const shiseiData = JSON.parse((shiseiRes.content[0] as { type: 'text'; text: string }).text)
  assert.equal(shiseiData.sfw_filtered, true)
  assert.equal(shiseiData.total_matched, 57)
  assert.ok(Array.isArray(shiseiData.items[0].views) && shiseiData.items[0].views.length >= 2)
  assert.match(shiseiData.items[0].license, /CC0/)

  const animeRes = await callTool('search_costumes', { tier: 'anime', query: 'sailor', limit: 5 })
  const animeData = JSON.parse((animeRes.content[0] as { type: 'text'; text: string }).text)
  assert.ok(animeData.total_matched > 0)
  assert.ok(animeData.items.every((c: any) => c.tier === '二次元' && !c.is_nsfw))

  const portraitRes = await callTool('search_portraits', { query: '短发', popular_only: true, limit: 3 })
  const portraitData = JSON.parse((portraitRes.content[0] as { type: 'text'; text: string }).text)
  assert.ok(portraitData.total_matched > 0)
  assert.equal(portraitData.items[0].popular, true)
  assert.match(portraitData.items[0].license, /CC0/)
})

test('get_item_detail returns full record, sibling angles, visual image block, and clean not-found error', async () => {
  const charDetail = await callTool('get_item_detail', { type: 'character', id: 'char_001', include_image: true })
  assert.equal(charDetail.isError, undefined)
  const charData = JSON.parse((charDetail.content[0] as { type: 'text'; text: string }).text)
  assert.equal(charData.id, 'char_001')
  assert.equal(charData.name, '林清禾')
  assert.equal(charDetail.content.filter((c) => c.type === 'image').length, 1)

  const poseDetail = await callTool('get_item_detail', { type: 'pose', id: 'full_single_P001_front', include_image: false })
  const poseData = JSON.parse((poseDetail.content[0] as { type: 'text'; text: string }).text)
  assert.ok(Array.isArray(poseData.all_angles) && poseData.all_angles.length >= 4)
  assert.equal(poseDetail.content.filter((c) => c.type === 'image').length, 0)

  const missing = await callTool('get_item_detail', { type: 'character', id: 'char_999999' })
  assert.equal(missing.isError, true)
})

test('compose_character_recipe and build_character_sheet_prompt produce ready-to-use URLs and prompts', async () => {
  const cardRecipe = await callTool('compose_character_recipe', {
    character_id: 'char_001',
    pose_id: 'full_single_P001_front',
    use_depth: true,
    style_preset: 'fashion',
    lang: 'zh',
  })
  const cardData = JSON.parse((cardRecipe.content[0] as { type: 'text'; text: string }).text)
  assert.equal(cardData.mode, 'character')
  assert.equal(cardData.reference_images.length, 2)
  assert.equal(cardData.reference_images[0].role, 'character_sheet')
  assert.match(cardData.reference_images[1].image_url, /\/img\/depth\//)
  assert.match(cardData.prompt, /林清禾/)

  const randomMix = await callTool('compose_character_recipe', {
    mode: 'mix',
    random: true,
    lang: 'en',
  })
  const mixData = JSON.parse((randomMix.content[0] as { type: 'text'; text: string }).text)
  assert.equal(mixData.mode, 'mix')
  assert.equal(mixData.reference_images.length, 3)
  assert.match(mixData.prompt, /Generate one cohesive/)

  const sheetPrompt = await callTool('build_character_sheet_prompt', {
    template: 'outfit',
    lang: 'en',
    base_character_id: 'char_001',
    reference_count: 1,
  })
  const sheetData = JSON.parse((sheetPrompt.content[0] as { type: 'text'; text: string }).text)
  assert.equal(sheetData.template.aspect_ratio, '3:2')
  assert.match(sheetData.prompt, /1 reference image\(s\) attached/)
  assert.match(sheetData.prompt, /ghost-mannequin/i)
})

test('MCP resources and prompts endpoints return valid specs and content', async () => {
  const resList = await rpc({ jsonrpc: '2.0', id: 10, method: 'resources/list' })
  assert.equal(resList.json.result.resources.length, 3)

  const tplList = await rpc({ jsonrpc: '2.0', id: 11, method: 'resources/templates/list' })
  assert.equal(tplList.json.result.resourceTemplates[0].uriTemplate, 'gallery://item/{type}/{id}')

  const itemRead = await rpc({
    jsonrpc: '2.0',
    id: 12,
    method: 'resources/read',
    params: { uri: 'gallery://item/character/char_001' },
  })
  const parsed = JSON.parse(itemRead.json.result.contents[0].text)
  assert.equal(parsed.id, 'char_001')

  const missingRead = await rpc({
    jsonrpc: '2.0',
    id: 13,
    method: 'resources/read',
    params: { uri: 'gallery://item/character/nope' },
  })
  assert.equal(missingRead.json.error.code, -32002)

  const promptList = await rpc({ jsonrpc: '2.0', id: 14, method: 'prompts/list' })
  assert.equal(promptList.json.result.prompts.length, 2)

  const promptGet = await rpc({
    jsonrpc: '2.0',
    id: 15,
    method: 'prompts/get',
    params: { name: 'design-character-sheet', arguments: { concept: 'red silk qipao', template: 'classic', lang: 'en' } },
  })
  assert.match(promptGet.json.result.messages[0].content.text, /red silk qipao/)
})

test('search_poses supports every advertised Chinese and English angle alias (#72)', async () => {
  const pairs: Array<[string, string]> = [
    ['正面', 'front'],
    ['斜侧', 'three-quarter'],
    ['侧面', 'side'],
    ['俯视', 'high'],
    ['仰视', 'low'],
  ]
  for (const [zhAngle, enAngle] of pairs) {
    const zhRes = await callTool('search_poses', { angle: zhAngle, limit: 2 })
    const enRes = await callTool('search_poses', { angle: enAngle, limit: 2 })
    const zhData = JSON.parse((zhRes.content[0] as { type: 'text'; text: string }).text)
    const enData = JSON.parse((enRes.content[0] as { type: 'text'; text: string }).text)
    assert.ok(zhData.total_matched > 0, `expected matches for ${zhAngle}`)
    assert.equal(enData.total_matched, zhData.total_matched, `angle ${enAngle} should match ${zhAngle}`)
    assert.equal(enData.items[0].angle, zhAngle)
  }
})

test('EN MCP prompts contain zero Chinese characters for catalog-backed recipes & sheets (#75)', async () => {
  const CJK_RE = /[\u4e00-\u9fff]/

  const charRecipe = await callTool('compose_character_recipe', {
    character_id: 'char_001',
    pose_id: 'full_single_P001_front',
    style_preset: 'fashion',
    lang: 'en',
  })
  const charData = JSON.parse((charRecipe.content[0] as { type: 'text'; text: string }).text)
  assert.equal(CJK_RE.test(charData.prompt), false, `EN character recipe leaked CJK:\n${charData.prompt}`)
  assert.match(charData.prompt, /Lin Qinghe/)
  for (const ref of charData.reference_images) {
    assert.equal(CJK_RE.test(ref.label), false, `EN character recipe label leaked CJK: ${ref.label}`)
  }

  const mixRecipe = await callTool('compose_character_recipe', {
    portrait_id: 'f71f980dde3',
    costume_id: 'SPR-0001',
    pose_id: 'full_single_P001_diag',
    style_preset: 'realistic',
    lang: 'en',
  })
  const mixData = JSON.parse((mixRecipe.content[0] as { type: 'text'; text: string }).text)
  assert.equal(CJK_RE.test(mixData.prompt), false, `EN mix recipe leaked CJK:\n${mixData.prompt}`)
  for (const ref of mixData.reference_images) {
    assert.equal(CJK_RE.test(ref.label), false, `EN mix recipe label leaked CJK: ${ref.label}`)
  }

  for (const template of ['outfit', 'lineup', 'studio', 'classic'] as const) {
    const sheetRes = await callTool('build_character_sheet_prompt', {
      template,
      lang: 'en',
      base_character_id: 'char_001',
      body_type: '丰满曼妙沙漏曲线（纤腰长腿、上围饱满）',
      reference_count: 1,
    })
    const sheetData = JSON.parse((sheetRes.content[0] as { type: 'text'; text: string }).text)
    assert.equal(CJK_RE.test(sheetData.prompt), false, `EN sheet (${template}) leaked CJK:\n${sheetData.prompt}`)
    assert.match(sheetData.prompt, /Curvy hourglass silhouette/)
  }
})

test('Worker returns 404 no-store when static image/data paths hit SPA HTML fallback (#74) and MCP omits bogus HTML previews (#80)', async () => {
  const spaFallbackHtml = '<!doctype html><html><body>SPA fallback</body></html>'
  const spaFallbackEnv: Env = {
    ASSETS: {
      async fetch(request: Request): Promise<Response> {
        const pathname = decodeURIComponent(new URL(request.url).pathname).replace(/^\/+/, '')
        // Simulate missing thumbnail / missing static asset returning SPA index.html (200 text/html + immutable)
        if (pathname.includes('char_9999') || pathname === 'thumbs/character/char_001.webp' || pathname === 'data/missing.json') {
          return new Response(spaFallbackHtml, {
            status: 200,
            headers: {
              'Content-Type': 'text/html; charset=utf-8',
              'Cache-Control': 'public, max-age=31536000, immutable',
            },
          })
        }
        return sharedEnv.ASSETS.fetch(request)
      },
    },
  }

  // #74: Missing /img/*, /thumbs/*, /data/* must return 404 + Cache-Control: no-store
  for (const missingPath of ['/img/character/char_9999.webp', '/thumbs/character/char_9999.webp', '/data/missing.json']) {
    const getRes = await worker.fetch(new Request(`${PUBLIC_ORIGIN}${missingPath}`), spaFallbackEnv)
    assert.equal(getRes.status, 404, `GET ${missingPath} should return 404`)
    assert.equal(getRes.headers.get('cache-control'), 'no-store')
    assert.match(getRes.headers.get('content-type') || '', /^text\/plain/i)

    const headRes = await worker.fetch(new Request(`${PUBLIC_ORIGIN}${missingPath}`, { method: 'HEAD' }), spaFallbackEnv)
    assert.equal(headRes.status, 404, `HEAD ${missingPath} should return 404`)
    assert.equal(headRes.headers.get('cache-control'), 'no-store')
    assert.equal(await headRes.text(), '')
  }

  // Existing static image still passes through with 200 + image/webp
  const okImgRes = await worker.fetch(new Request(`${PUBLIC_ORIGIN}/img/character/char_001.webp`), spaFallbackEnv)
  assert.equal(okImgRes.status, 200)
  assert.equal(okImgRes.headers.get('content-type'), 'image/webp')

  // Conditional 304 Not Modified responses on /data/* or /img/* must pass through untouched
  const notModifiedEnv: Env = {
    ASSETS: {
      async fetch(): Promise<Response> {
        return new Response(null, { status: 304, headers: { ETag: '"abc123"' } })
      },
    },
  }
  const res304 = await worker.fetch(
    new Request(`${PUBLIC_ORIGIN}/data/pose-zh.json`, { headers: { 'If-None-Match': '"abc123"' } }),
    notModifiedEnv,
  )
  assert.equal(res304.status, 304)

  // #80: MCP get_item_detail must omit image block (never return HTML as image) when thumbnail falls back to index.html
  const detailRpc = await rpc(
    {
      jsonrpc: '2.0',
      id: 99,
      method: 'tools/call',
      params: { name: 'get_item_detail', arguments: { type: 'character', id: 'char_001', include_image: true } },
    },
    { env: spaFallbackEnv },
  )
  assert.equal(detailRpc.status, 200)
  const content = detailRpc.json.result.content as Array<{ type: string; mimeType?: string }>
  assert.equal(content.filter((c) => c.type === 'image').length, 0)
})

test('Worker serves SPA routes via / (without 307 redirect) and returns 404 for unknown files/APIs under not_found_handling=none', async () => {
  const spaHtml = '<!doctype html><html><body>AI Pose Gallery</body></html>'
  const cfAutoTrailingSlashEnv: Env = {
    ASSETS: {
      async fetch(request: Request): Promise<Response> {
        const pathname = new URL(request.url).pathname
        // Simulate Cloudflare Static Assets default html_handling="auto-trailing-slash" + not_found_handling="none"
        if (pathname === '/') {
          return new Response(request.method === 'HEAD' ? null : spaHtml, {
            status: 200,
            headers: {
              'Content-Type': 'text/html; charset=utf-8',
              'Cache-Control': 'public, max-age=0, must-revalidate',
            },
          })
        }
        if (pathname === '/index.html') {
          return new Response(null, { status: 307, headers: { Location: '/' } })
        }
        return new Response('Not Found', { status: 404 })
      },
    },
  }

  // Deep-linked SPA routes return 200 HTML (not 307 redirect to /)
  for (const spaPath of ['/poses', '/characters', '/character-studio', '/mcp-guide']) {
    const res = await worker.fetch(new Request(`${PUBLIC_ORIGIN}${spaPath}`), cfAutoTrailingSlashEnv)
    assert.equal(res.status, 200, `GET ${spaPath} should serve SPA shell with 200`)
    assert.match(res.headers.get('content-type') || '', /^text\/html/i)
    assert.equal(await res.text(), spaHtml)

    const headRes = await worker.fetch(new Request(`${PUBLIC_ORIGIN}${spaPath}`, { method: 'HEAD' }), cfAutoTrailingSlashEnv)
    assert.equal(headRes.status, 200, `HEAD ${spaPath} should return 200`)
    assert.equal(await headRes.text(), '')
  }

  // Non-GET/HEAD on unknown SPA path returns 404
  const postSpa = await worker.fetch(new Request(`${PUBLIC_ORIGIN}/poses`, { method: 'POST' }), cfAutoTrailingSlashEnv)
  assert.equal(postSpa.status, 404)

  // Missing static files (including asset prefixes and dotted filenames) and unknown /api/* return 404 no-store
  for (const missing of ['/img/missing.webp', '/thumbs/missing.webp', '/data/missing.json', '/assets/missing.js', '/favicon.ico', '/api/unknown']) {
    const res = await worker.fetch(new Request(`${PUBLIC_ORIGIN}${missing}`), cfAutoTrailingSlashEnv)
    assert.equal(res.status, 404, `GET ${missing} should return 404`)
    assert.equal(res.headers.get('cache-control'), 'no-store')
  }

  // wrangler.jsonc must NOT route /img/*, /thumbs/*, /data/* through run_worker_first
  const wranglerText = readFileSync(join(ROOT, 'wrangler.jsonc'), 'utf8')
  assert.match(wranglerText, /"not_found_handling"\s*:\s*"none"/)
  assert.doesNotMatch(wranglerText, /"run_worker_first"[^\]]*"\/img\/\*"/)
  assert.doesNotMatch(wranglerText, /"run_worker_first"[^\]]*"\/thumbs\/\*"/)
  assert.doesNotMatch(wranglerText, /"run_worker_first"[^\]]*"\/data\/\*"/)
})

test('local data path safety check exists on disk', () => {
  assert.equal(existsSync(join(ROOT, 'data/character-zh.json')), true)
})

function toolJson(result: Awaited<ReturnType<typeof callTool>>): any {
  const block = result.content.find((b) => b.type === 'text') as { type: 'text'; text: string } | undefined
  return JSON.parse(block?.text || '{}')
}

function assertLocalFilesExist(item: any) {
  const lp = item.local_paths
  assert.ok(lp, `${item.id} should expose local_paths`)
  const paths: string[] = []
  for (const key of ['image', 'thumbnail', 'preview', 'depth_image', 'depth_thumbnail']) {
    if (lp[key]) paths.push(lp[key])
  }
  for (const v of lp.views || []) {
    if (v.image) paths.push(v.image)
    if (v.thumbnail) paths.push(v.thumbnail)
  }
  assert.ok(paths.length > 0)
  for (const p of paths) {
    assert.doesNotMatch(p, /^(https?:|data:)/i)
    assert.equal(existsSync(join(ROOT, p)), true, `missing local asset ${p}`)
  }
}

test('MCP search parameters really filter: query, limit, offset, category, style, gender, angle, use_depth, include_nsfw, source, tier', async () => {
  const c1 = toolJson(await callTool('search_characters', { query: '旗袍', limit: 3 }))
  assert.equal(c1.total_matched, 49)
  assert.equal(c1.returned, 3)
  assert.deepEqual(c1.items.map((x: any) => x.id), ['char_056', 'char_057', 'char_062'])
  const c2 = toolJson(await callTool('search_characters', { query: '旗袍', limit: 3, offset: 3 }))
  assert.equal(c2.total_matched, 49)
  assert.equal(c2.offset, 3)
  assert.equal(c2.items.some((x: any) => c1.items.some((y: any) => y.id === x.id)), false)
  const c3 = toolJson(await callTool('search_characters', { category: '纯欲辣妹', limit: 4 }))
  assert.equal(c3.total_matched, 110)
  assert.equal(c3.items.every((x: any) => x.category === '纯欲辣妹'), true)
  const c4 = toolJson(await callTool('search_characters', { style: '二次元', gender: '女', limit: 5 }))
  assert.equal(c4.total_matched, 79)
  assert.equal(c4.items.every((x: any) => x.style === '二次元' && x.gender === '女'), true)
  assert.equal(toolJson(await callTool('search_characters', { query: 'zzzznotexist', limit: 3 })).total_matched, 0)

  const p1 = toolJson(await callTool('search_poses', { query: 'kneeling', limit: 3 }))
  assert.equal(p1.total_matched, 75)
  assert.equal(p1.items.length, 3)
  const p2 = toolJson(await callTool('search_poses', { query: 'kneeling', limit: 3, offset: 3 }))
  assert.equal(p2.total_matched, 75)
  assert.equal(p2.offset, 3)
  assert.equal(p2.items.some((x: any) => p1.items.some((y: any) => y.id === x.id)), false)
  const p3 = toolJson(await callTool('search_poses', { angle: '侧面', limit: 3 }))
  assert.equal(p3.total_matched, 153)
  assert.equal(p3.items.every((x: any) => x.angle === '侧面' && x.mode === 'mannequin'), true)
  const p4 = toolJson(await callTool('search_poses', { angle: 'side', use_depth: true, limit: 3 }))
  assert.equal(p4.total_matched, 153)
  assert.deepEqual(p4.items.map((x: any) => x.id), p3.items.map((x: any) => x.id))
  assert.equal(p4.items.every((x: any) => x.mode === 'depth' && /\/img\/depth\/.*\.webp$/.test(x.image_url) && /\.png$/.test(x.mannequin_url)), true)
  assert.equal(toolJson(await callTool('search_poses', { system: '全身单人・性感系', include_nsfw: false, limit: 3 })).total_matched, 0)
  const p5 = toolJson(await callTool('search_poses', { system: '全身单人・性感系', include_nsfw: true, limit: 3 }))
  assert.equal(p5.total_matched, 399)
  assert.equal(p5.items.every((x: any) => x.is_nsfw === true), true)

  const o1 = toolJson(await callTool('search_costumes', { query: '连裤袜', limit: 5 }))
  assert.equal(o1.total_matched, 442)
  assert.equal(o1.items.every((x: any) => x.name.includes('连裤袜')), true)
  assert.equal(toolJson(await callTool('search_costumes', { query: 'zzzznotexist', limit: 5 })).total_matched, 0)
  const o2 = toolJson(await callTool('search_costumes', { source: 'shisei', limit: 3 }))
  assert.equal(o2.total_matched, 57)
  assert.equal(o2.items.every((x: any) => x.id.startsWith('shisei-')), true)
  const o3 = toolJson(await callTool('search_costumes', { tier: '二次元', limit: 3 }))
  assert.equal(o3.total_matched, 1380)
  assert.equal(o3.items.every((x: any) => x.tier === '二次元' && x.local_paths === undefined), true)

  const r1 = toolJson(await callTool('search_portraits', { hair_length: '短发', popular_only: true, limit: 3 }))
  assert.equal(r1.total_matched, 10)
  assert.equal(r1.items.every((x: any) => x.hair_length === '短发' && x.popular === true), true)
})

test('MCP returns repository-relative local_paths only for local assets, and recipe/detail carry them too', async () => {
  const ch = toolJson(await callTool('search_characters', { query: '旗袍', limit: 3 }))
  for (const item of ch.items) {
    assert.equal(item.local_paths.image, `img/character/${item.id}.webp`)
    assert.equal(item.local_paths.thumbnail, `thumbs/character/${item.id}.webp`)
    assertLocalFilesExist(item)
  }
  const po = toolJson(await callTool('search_poses', { angle: 'side', use_depth: true, limit: 3 }))
  for (const item of po.items) {
    assertLocalFilesExist(item)
    assert.match(item.local_paths.depth_image, /^img\/depth\/.*\.webp$/)
    assert.match(item.local_paths.depth_thumbnail, /^thumbs\/depth\/.*\.webp$/)
    assert.match(item.local_paths.image, /^img\/.*\.png$/)
  }
  const co = toolJson(await callTool('search_costumes', { source: 'shisei', limit: 3 }))
  for (const item of co.items) {
    assertLocalFilesExist(item)
    assert.equal(item.local_paths.views.length, 4)
  }
  const re = toolJson(await callTool('search_costumes', { tier: '二次元', limit: 3 }))
  for (const item of re.items) {
    assert.equal(item.local_paths, undefined)
    assert.match(item.image_url, /^https:\/\//)
  }
  const pt = toolJson(await callTool('search_portraits', { limit: 3 }))
  for (const item of pt.items) assertLocalFilesExist(item)

  const detail = toolJson(await callTool('get_item_detail', { type: 'pose', id: 'full_single_P001_side', use_depth: true }))
  assert.equal(detail.mode, 'depth')
  assert.match(detail.image_url, /\/img\/depth\/full_single_P001_side\.webp$/)
  assertLocalFilesExist(detail)
  const recipe = toolJson(await callTool('compose_character_recipe', { character_id: 'char_001', costume_id: 'SUM-0170', pose_id: 'full_single_P001_front', use_depth: true }))
  assert.equal(recipe.reference_images.length, 3)
  for (const ref of recipe.reference_images) {
    assert.equal(existsSync(join(ROOT, ref.local_image_path)), true, `missing recipe local image ${ref.local_image_path}`)
    assert.equal(existsSync(join(ROOT, ref.local_thumbnail_path)), true, `missing recipe local thumb ${ref.local_thumbnail_path}`)
  }
  assert.match(recipe.reference_images.find((x: any) => x.role === 'pose').local_image_path, /^img\/depth\/full_single_P001_front\.webp$/)
  const remoteRecipe = toolJson(await callTool('compose_character_recipe', { costume_id: 'gia-anime-SPR-0001' }))
  assert.equal(remoteRecipe.reference_images.length, 1)
  assert.equal(remoteRecipe.reference_images[0].local_image_path, undefined)
  assert.equal(remoteRecipe.reference_images[0].local_thumbnail_path, undefined)
})

test('MCP stocking_keyword filters by metadata keyword family and rejects unknown values', async () => {
  const black = toolJson(await callTool('search_characters', { stocking_keyword: '黑丝', limit: 20 }))
  assert.equal(black.total_matched, 53)
  assert.equal(black.returned, 20)
  assert.equal(black.items.some((x: any) => x.id === 'char_038'), false, '黑丝绒 fabric must not count as 黑丝 stockings')
  const white = toolJson(await callTool('search_characters', { stocking_keyword: '白丝', limit: 5 }))
  assert.equal(white.total_matched, 31)
  const anyCh = toolJson(await callTool('search_characters', { stocking_keyword: '丝袜', limit: 7 }))
  assert.equal(anyCh.total_matched, 138)
  assert.equal(anyCh.returned, 7)
  const bad = await callTool('search_characters', { stocking_keyword: '不存在词', limit: 3 })
  assert.equal(bad.isError, true)
  assert.match((bad.content[0] as any).text, /Invalid stocking_keyword/)

  const coBlack = toolJson(await callTool('search_costumes', { stocking_keyword: '黑丝', limit: 10 }))
  assert.equal(coBlack.total_matched, 172)
  assert.equal(coBlack.returned, 10)
  assert.equal(coBlack.items.every((x: any) => x.name.includes('黑') || x.name.includes('丝袜')), true)
  const stockings = toolJson(await callTool('search_costumes', { stocking_keyword: 'stockings', include_nsfw: true, limit: 5 }))
  assert.equal(stockings.total_matched, 503)
  assert.equal(stockings.returned, 5)
  assert.equal(stockings.items.every((x: any) => /丝袜|stockings/.test(`${x.name} ${x.english_keywords}`)), true)
  const tights = toolJson(await callTool('search_costumes', { stocking_keyword: 'tights', limit: 5 }))
  // 442 Chinese-labelled tights plus one CharaDB item tagged only with English "pantyhose".
  assert.equal(tights.total_matched, 443)
  const badCo = await callTool('search_costumes', { stocking_keyword: '不存在词', limit: 3 })
  assert.equal(badCo.isError, true)
})
