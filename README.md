# SpamBot.ai - Hybrid AI Bot Detection Platform

SpamBot.ai is an enterprise-grade cybersecurity platform that uses a hybrid AI architecture (CatBoost for behavior, DistilBERT for semantics, and GraphSAGE for structure) to detect malicious social network accounts.

## Prerequisites
- **Python 3.9+** (For the FastAPI Backend)
- **Node.js 18+** (For the React/Vite Frontend)
- **Docker & Docker Compose** (Optional, for containerized deployment)

---

## Method 1: Running Locally (Development Mode)

You will need to open **two separate terminal windows**.

### 1. Start the FastAPI Backend
Open your first terminal and run the following:
```powershell
cd backend
# Activate the virtual environment
.\venv\Scripts\Activate.ps1
# Start the Uvicorn server
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```
The backend API will be available at `http://localhost:8000`. You can view the Swagger UI documentation at `http://localhost:8000/docs`.

### 2. Start the React Frontend
Open your second terminal and run the following:
```powershell
cd frontend
# Install dependencies (if you haven't already)
npm install
# Start the Vite development server
npm run dev
```
The dashboard will be available at `http://localhost:5173`. 

*Note: For the Investigation Demo Cases to work, ensure the backend is running simultaneously on Port 8000!*

---

## Method 2: Running with Docker (Production/Demo Mode)

If you have Docker Desktop installed, you can spin up the entire full-stack application (Nginx frontend + Uvicorn backend) with a single command.

Open a terminal at the root of the project (where `docker-compose.yml` is located) and run:

```powershell
docker-compose up --build -d
```

- **Frontend Interface:** `http://localhost:80`
- **Backend API:** `http://localhost:8000`

To stop the Docker containers, run:
```powershell
docker-compose down
```
