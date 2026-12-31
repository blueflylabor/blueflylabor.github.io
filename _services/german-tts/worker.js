// Deploy as a Cloudflare Worker. Configure secrets before enabling access.
export default {
  async fetch(request, env) {
    const origin = request.headers.get('Origin');
    const headers = {
      'Access-Control-Allow-Origin': env.ALLOWED_ORIGIN || 'null',
      'Access-Control-Allow-Methods': 'POST, OPTIONS',
      'Access-Control-Allow-Headers': 'Authorization, Content-Type',
      'Vary': 'Origin',
      'Cache-Control': 'no-store'
    };
    const reply = (message, status) => new Response(message, { status, headers });
    if (!env.ALLOWED_ORIGIN || origin !== env.ALLOWED_ORIGIN) return reply('Forbidden', 403);
    if (request.method === 'OPTIONS') return new Response(null, { status: 204, headers });
    if (request.method !== 'POST') return reply('Method not allowed', 405);
    if (!env.ACCESS_TOKEN || request.headers.get('Authorization') !== 'Bearer ' + env.ACCESS_TOKEN) {
      return reply('Unauthorized', 401);
    }
    if (!env.ELEVENLABS_API_KEY || !env.VOICE_ID) return reply('Service not configured', 503);
    // Bound the request body before parsing, including requests without Content-Length.
    const reader = request.body?.getReader();
    if (!reader) return reply('Missing body', 400);
    const chunks = [];
    let size = 0;
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      size += value.byteLength;
      if (size > 10000) {
        await reader.cancel();
        return reply('Request too large', 413);
      }
      chunks.push(value);
    }
    let body;
    try {
      body = JSON.parse(await new Blob(chunks).text());
    } catch {
      return reply('Invalid JSON', 400);
    }
    if (typeof body?.text !== 'string' || !body.text.trim() || body.text.length > 2000) {
      return reply('Invalid text', 400);
    }
    try {
      const upstream = await fetch('https://api.elevenlabs.io/v1/text-to-speech/' + encodeURIComponent(env.VOICE_ID), {
        method: 'POST',
        headers: { 'xi-api-key': env.ELEVENLABS_API_KEY, 'Content-Type': 'application/json' },
        body: JSON.stringify({
          text: body.text.trim(),
          model_id: env.MODEL_ID || 'eleven_v4'
        })
      });
      if (!upstream.ok) return reply('Speech provider error', upstream.status === 429 ? 429 : 502);
      return new Response(upstream.body, { headers: { ...headers, 'Content-Type': 'audio/mpeg' } });
    } catch {
      return reply('Speech provider unavailable', 502);
    }
  }
};
