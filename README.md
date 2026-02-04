# Backend Deployment

## 📦 Files in this directory

All files needed for backend deployment are here:

- `app.py` - Main FastAPI application
- `alert_system.py` - Alert handler  
- `alert_config.json` - Alert configuration
- `baseline_stats.json` - PSI baseline data
- `requirements.txt` - Python dependencies
- `Procfile` - Deployment command
- `runtime.txt` - Python version
- `models/` - ML models directory
  - `traffic_primary_model.pkl`
  - `weather_encoder.pkl`
  - `failure_predictor.pkl`

## 🚀 Deploy to Render

### Step 1: Push to GitHub
```bash
cd backend
git init
git add .
git commit -m "Backend deployment"
git remote add origin https://github.com/yourusername/your-backend-repo.git
git push -u origin main
```

### Step 2: Deploy on Render
1. Go to https://render.com
2. Click "New +" → "Web Service"
3. Connect your GitHub repository
4. Configure:
   - **Name**: `ai-pred-api`
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: (leave empty, uses Procfile)
5. Click "Create Web Service"

### Step 3: Get Your API URL
After deployment completes:
- Your API: `https://ai-pred-api.onrender.com`
- API Docs: `https://ai-pred-api.onrender.com/docs`

## ✅ Test Your Deployment

Visit: `https://your-app.onrender.com/docs`

Test endpoints:
- `/failure-risk` - Get failure probability
- `/drift-status` - Get drift metrics
- `/predict` - Make predictions

## 📝 Next Steps

After backend is deployed:
1. Copy your API URL
2. Deploy frontend with this URL as environment variable
