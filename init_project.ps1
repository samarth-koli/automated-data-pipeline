# =========================================================
# StockSense Academy - Architecture Initialization Script
# =========================================================

Write-Host "🚀 Initializing StockSense Academy Architecture..." -ForegroundColor Cyan

# 1. Initialize Next.js Frontend
Write-Host "`n📦 Setting up Next.js Frontend (React, Tailwind, TypeScript)..." -ForegroundColor Yellow
npx -y create-next-app@latest frontend --typescript --tailwind --eslint --app --src-dir --import-alias "@/*" --use-npm

# Navigate to frontend and install Gamification/UI dependencies
Set-Location -Path frontend
Write-Host "`n🎨 Installing Frontend Dependencies (Framer Motion, Lucide Icons, Zustand)..." -ForegroundColor Yellow
npm install framer-motion lucide-react zustand clsx tailwind-merge
Set-Location -Path ..

# 2. Initialize Node.js Backend
Write-Host "`n⚙️ Setting up Node.js Backend..." -ForegroundColor Yellow
New-Item -ItemType Directory -Force -Path backend | Out-Null
Set-Location -Path backend
npm init -y | Out-Null
npm install express cors dotenv pg
npm install -D typescript @types/node @types/express ts-node nodemon prisma
npx -y tsc --init

# Create basic backend structure
New-Item -ItemType Directory -Force -Path src | Out-Null
New-Item -ItemType File -Force -Path src/server.ts | Out-Null

Set-Content -Path src/server.ts -Value "import express from 'express';`nimport cors from 'cors';`n`nconst app = express();`napp.use(cors());`napp.use(express.json());`n`napp.get('/', (req, res) => {`n  res.json({ message: 'StockSense API is running!' });`n});`n`nconst PORT = process.env.PORT || 5000;`napp.listen(PORT, () => {`n  console.log(`\`Server running on port ${PORT}\`);`n});"

Set-Location -Path ..

Write-Host "`n✅ Architecture Initialization Complete!" -ForegroundColor Green
Write-Host "Frontend is in the /frontend directory."
Write-Host "Backend is in the /backend directory."
