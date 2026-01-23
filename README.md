# PersonaPlex chat (Hugging Face · React + Vite)

Moderné UI pre streaming chat nad modelom `nvidia/personaplex-7b-v1` cez Hugging Face Inference API. Frontend je čistý React + TypeScript bez backendu, pripravený na GitHub a Netlify.

## Rýchly štart lokálne
1) **Node 20+ odporúčané.** Lokálne bežím na Node 18; Vite odporúča 20.19+, takže upgrade je plus.  
2) `npm install`  
3) Vytvor `.env.local` a doplň token:
   ```
   VITE_HF_TOKEN=hf_...your_token_here...
   ```
4) `npm run dev` a otvor `http://localhost:5173`.

## Hugging Face príprava
- Model: `nvidia/personaplex-7b-v1` cez endpoint `https://api-inference.huggingface.co/v1/chat/completions`.  
- Token: v Hugging Face Settings → Access Tokens → vytvor Personal Access Token s právom `inference:read`.  
- Token **nedávaj do kódu** ani do GitHubu; používaj environment variables (lokálne `.env.local`, na Netlify v UI).  
- System prompt je súčasťou frontend kódu v `src/App.tsx` a dá sa prispôsobiť.

## GitHub publikovanie
```bash
git init
git add .
git commit -m "feat: ai chat ui for nvidia/personaplex-7b-v1"
# vytvor repozitár na GitHube (napr. ai-chat-nvidia-powered)
git remote add origin git@github.com:<user>/ai-chat-nvidia-powered.git
git push -u origin main
```

## Deploy na Netlify
- Build command: `npm run build`
- Publish dir: `dist`
- Environment variables v Netlify UI: `VITE_HF_TOKEN=hf_...`
- Po deploji je app statická; token zostáva skrytý na server-side cez env vars.

## Používanie UI
- Chatuje cez streaming `data:` eventy priamo z HF API.  
- Rýchle prompty sú v pravom paneli, tlačidlom sa prepíše input.  
- Tlačidlo **Stop** preruší prebiehajúci streaming (AbortController).  
- Ak token chýba, UI vypíše hlášku a blokuje odoslanie.
