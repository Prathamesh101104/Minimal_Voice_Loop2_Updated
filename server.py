

"""server.py

Webhook server to handle outbound call requests, initiate calls via Vobiz API,
and handle subsequent WebSocket connections for Media Streams.
"""

import base64
import json
import os
import re
import sys
import urllib.parse
from contextlib import asynccontextmanager
from datetime import datetime, timezone, timedelta

# IST = UTC+05:30
_IST = timezone(timedelta(hours=5, minutes=30))

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

import aiohttp
import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query, Request, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from bot import bot, close_sarvam_session
from pipecat.runner.types import WebSocketRunnerArguments

load_dotenv(override=True)


# ----------------- ACTIVE CALLS TRACKING ----------------- #

# Dictionary to store active call information
# In production, use Redis or a database instead of in-memory dict
active_calls = {}


# ----------------- HELPERS ----------------- #


async def make_vobiz_call(
    session: aiohttp.ClientSession, to_number: str, from_number: str, answer_url: str
):
    """Make an outbound call using Vobiz's REST API."""
    print("\n[DEBUG] ========== VOBIZ API CALL START ==========")

    auth_id = os.getenv("VOBIZ_AUTH_ID")
    auth_token = os.getenv("VOBIZ_AUTH_TOKEN")

    if not auth_id:
        raise ValueError("Missing Vobiz Auth ID (VOBIZ_AUTH_ID)")

    if not auth_token:
        raise ValueError("Missing Vobiz Auth Token (VOBIZ_AUTH_TOKEN)")

    print(f"[DEBUG] Auth ID: {auth_id}")
    # Log only the last 4 chars so we can tell tokens apart in logs without
    # leaking ~50% of the secret. Drop the whole line if even that is too much.
    print(f"[DEBUG] Auth Token: ...{auth_token[-4:]}")

    headers = {
        "Content-Type": "application/json",
        "X-Auth-ID": auth_id,
        "X-Auth-Token": auth_token,
    }

    data = {
        "to": to_number,
        "from": from_number,
        "answer_url": answer_url,
        "answer_method": "POST",
    }

    url = f"https://api.vobiz.ai/api/v1/Account/{auth_id}/Call/"

    print(f"[DEBUG] API URL: {url}")
    print(f"[DEBUG] Request Headers: {headers}")
    print(f"[DEBUG] Request Body: {json.dumps(data, indent=2)}")
    print(f"[DEBUG] Answer URL being sent: {answer_url}")

    try:
        async with session.post(url, headers=headers, json=data) as response:
            response_text = await response.text()
            print(f"[DEBUG] Response Status: {response.status}")
            print(f"[DEBUG] Response Body: {response_text}")

            if response.status != 201:
                print(f"[ERROR] Vobiz API call failed!")
                print(f"[ERROR] Status: {response.status}")
                print(f"[ERROR] Response: {response_text}")
                raise Exception(f"Vobiz API error ({response.status}): {response_text}")

            result = json.loads(response_text)
            print(f"[SUCCESS] Vobiz API call successful!")
            print(f"[SUCCESS] Call UUID: {result.get('call_uuid', 'N/A')}")
            print("[DEBUG] ========== VOBIZ API CALL END ==========\n")
            return result

    except Exception as e:
        print(f"[ERROR] Exception during Vobiz API call: {e}")
        print(f"[ERROR] Exception type: {type(e).__name__}")
        import traceback
        print(f"[ERROR] Traceback:\n{traceback.format_exc()}")
        print("[DEBUG] ========== VOBIZ API CALL END (WITH ERROR) ==========\n")
        raise


def get_host_and_protocol(request: Request = None):
    """Get host and protocol, prioritizing PUBLIC_URL environment variable.

    Returns:
        tuple: (host, protocol)
    """
    public_url = os.getenv("PUBLIC_URL")

    if public_url:
        # Use configured public URL
        print(f"[INFO] Using PUBLIC_URL from environment: {public_url}")
        # Extract host and protocol from PUBLIC_URL
        if public_url.startswith("https://"):
            protocol = "https"
            host = public_url.replace("https://", "").rstrip("/")
        elif public_url.startswith("http://"):
            protocol = "http"
            host = public_url.replace("http://", "").rstrip("/")
        else:
            # No protocol specified, assume https
            protocol = "https"
            host = public_url.rstrip("/")
        print(f"[INFO] Extracted - Host: {host}, Protocol: {protocol}")
        return host, protocol
    else:
        # Fall back to request headers
        if request is None:
            raise ValueError("Request object required when PUBLIC_URL is not set")

        host = request.headers.get("host")
        if not host:
            raise ValueError("Cannot determine server host from request headers")

        print(f"[DEBUG] Host from request headers: {host}")

        # Detect protocol
        # Check X-Forwarded-Proto header (set by ngrok/proxies) or scheme
        forwarded_proto = request.headers.get("x-forwarded-proto", "")
        if forwarded_proto:
            protocol = forwarded_proto
        else:
            # Fall back to checking if host looks like localhost
            protocol = (
                "http"
                if host.startswith("localhost") or host.startswith("127.0.0.1")
                else "https"
            )

        # Warn if using localhost without PUBLIC_URL set
        if host.startswith("localhost") or host.startswith("127.0.0.1"):
            print("[WARNING] [WARN]  Using localhost for URL!")
            print("[WARNING] [WARN]  Vobiz will NOT be able to reach this URL!")
            print("[WARNING] [WARN]  Solution: Set PUBLIC_URL in .env")

        print(f"[DEBUG] Detected protocol: {protocol}")
        return host, protocol


def get_websocket_url(host: str):
    """Construct WebSocket URL for Vobiz Stream XML.

    """
    env = os.getenv("ENV", "local").lower()

    if env == "production":
        # Production WebSocket endpoint, configured via env var. Set this
        # to the public wss:// URL where your bot is reachable (e.g. a
        # Pipecat Cloud agent endpoint or your own deployment).
        prod_ws_url = os.getenv("VOBIZ_PROD_WS_URL")
        if not prod_ws_url:
            raise ValueError(
                "ENV=production but VOBIZ_PROD_WS_URL is not set. "
                "Set it to the wss:// URL where your bot is hosted."
            )
        return prod_ws_url
    else:
        # Return WebSocket URL for local/ngrok deployment
        return f"wss://{host}/voice/ws"


# ----------------- API ----------------- #


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Create aiohttp session for Vobiz API calls
    app.state.session = aiohttp.ClientSession()
    yield
    # Close session when shutting down
    await app.state.session.close()
    try:
        await close_sarvam_session()
    except Exception:
        pass


app = FastAPI(lifespan=lifespan)


@app.middleware("http")
async def add_ngrok_header(request: Request, call_next):
    response = await call_next(request)
    response.headers["ngrok-skip-browser-warning"] = "true"
    return response


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all origins for testing
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount pre-recorded audio assets directory
assets_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
if os.path.exists(assets_dir):
    app.mount("/assets", StaticFiles(directory=assets_dir), name="assets"
)


@app.get("/phone-info")
async def get_phone_info():
    """Return virtual phone number info for website integration."""
    vobiz_number = os.getenv("VOBIZ_PHONE_NUMBER", "+918071581621")
    formatted = vobiz_number
    if vobiz_number.startswith("+91") and len(vobiz_number) == 13:
        formatted = f"+91 {vobiz_number[3:8]} {vobiz_number[8:]}"
    elif vobiz_number.startswith("+1") and len(vobiz_number) == 12:
        formatted = f"+1 ({vobiz_number[2:5]}) {vobiz_number[5:8]}-{vobiz_number[8:]}"
    return JSONResponse({
        "phone_number": vobiz_number,
        "formatted": formatted,
        "status": "ready",
        "agent": "Nimbus AI Voice Agent"
    })


@app.post("/start")
async def initiate_outbound_call(request: Request) -> JSONResponse:
    """Handle outbound call request and initiate call via Vobiz."""
    print("Received outbound call request")

    try:
        data = await request.json()

        # Validate request data
        if not data.get("phone_number"):
            raise HTTPException(
                status_code=400, detail="Missing 'phone_number' in the request body"
            )

        # Extract the phone number to dial and normalize format
        raw_number = str(data["phone_number"]).strip()
        cleaned_number = re.sub(r"[\s\-\(\)]", "", raw_number)
        if not cleaned_number.startswith("+"):
            if len(cleaned_number) == 10:
                cleaned_number = f"+91{cleaned_number}"
            else:
                cleaned_number = f"+{cleaned_number}"
        phone_number = cleaned_number

        # Extract body data if provided
        body_data = data.get("body", {})
        print(f"\n[INFO] Processing outbound call to {phone_number}")
        print(f"[DEBUG] Body data: {body_data}")

        # Get server URL for answer URL using helper function
        host, protocol = get_host_and_protocol(request)

        # Add body data as query parameters to answer URL
        answer_url = f"{protocol}://{host}/answer"
        if body_data:
            body_json = json.dumps(body_data)
            body_encoded = urllib.parse.quote(body_json)
            answer_url = f"{answer_url}?body_data={body_encoded}"

        print(f"[INFO] Answer URL that will be sent to Vobiz: {answer_url}")

        # Get the from number (optional - can be provided in request body)
        from_number = data.get("from_number") or os.getenv("VOBIZ_PHONE_NUMBER")
        print(f"[DEBUG] From number: {from_number}")

        if not from_number:
            print("[ERROR] VOBIZ_PHONE_NUMBER not set in environment and 'from_number' not provided in request")
            raise HTTPException(
                status_code=400,
                detail="Either set VOBIZ_PHONE_NUMBER in .env or provide 'from_number' in request body"
            )

        # Initiate outbound call via Vobiz
        try:
            print(f"[INFO] Initiating Vobiz API call...")
            call_result = await make_vobiz_call(
                session=request.app.state.session,
                to_number=phone_number,
                from_number=from_number,
                answer_url=answer_url,
            )

            # Extract call UUID from Vobiz response
            call_uuid = call_result.get("request_uuid") or call_result.get("call_uuid") or "unknown"
            print(f"[SUCCESS] Call initiated successfully! Call UUID: {call_uuid}")

            # Pre-create entry in active_calls for transfer tracking
            # This allows /answer to check transfer state using CallUUID from Vobiz
            if call_uuid and call_uuid != "unknown":
                active_calls[call_uuid] = {
                    "status": "initiated",
                    "started_at": datetime.now().isoformat(),
                    "transfer_requested": False,
                    "websocket": None
                }
                print(f"[CALL] Pre-registered call {call_uuid} in active_calls")

        except Exception as e:
            print(f"[ERROR] Failed to initiate Vobiz call: {e}")
            import traceback
            print(f"[ERROR] Full traceback:\n{traceback.format_exc()}")
            raise HTTPException(status_code=500, detail=f"Failed to initiate call: {str(e)}")

    except HTTPException:
        raise
    except Exception as e:
        print(f"Unexpected error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Server error: {str(e)}")

    return JSONResponse(
        {
            "call_uuid": call_uuid,
            "status": "call_initiated",
            "phone_number": phone_number,
        }
    )


@app.api_route("/answer", methods=["GET", "POST"])
@app.api_route("/answe/answer", methods=["GET", "POST"])
@app.api_route("/answer/", methods=["GET", "POST"])
async def get_answer_xml(
    request: Request,
    CallUUID: str = Query(None, description="Vobiz call UUID"),
    body_data: str = Query(None, description="JSON encoded body data"),
) -> HTMLResponse:
    """Return XML instructions for connecting call to WebSocket or transferring to human."""
    print("\n[ANSWER] ========== ANSWER XML REQUEST ==========")

    # Extract CallUUID from Query param or POST Form data
    call_uuid = CallUUID or request.query_params.get("CallUUID") or request.query_params.get("call_uuid")
    if not call_uuid and request.method == "POST":
        try:
            form = await request.form()
            call_uuid = form.get("CallUUID") or form.get("call_uuid")
        except Exception:
            pass

    print(f"[ANSWER] Call UUID: {call_uuid}")

    # Parse body data from query parameter
    parsed_body_data = {}
    if body_data:
        try:
            parsed_body_data = json.loads(body_data)
        except json.JSONDecodeError:
            print(f"[ANSWER] Failed to parse body data: {body_data}")

    # Check if this call is marked for transfer
    if call_uuid and call_uuid in active_calls:
        call_info = active_calls[call_uuid]
        if call_info.get("transfer_requested"):
            print(f"[ANSWER] [XFER] Call {call_uuid} is marked for transfer - returning Dial XML")

            # Get transfer destination from env. No hardcoded default -- fail loud.
            agent_number = os.getenv("TRANSFER_AGENT_NUMBER")
            if not agent_number:
                raise HTTPException(
                    status_code=500,
                    detail="TRANSFER_AGENT_NUMBER not configured in .env",
                )

            # Return transfer XML with Dial element
            xml_content = f"""<?xml version="1.0" encoding="UTF-8"?>
<Response>
    <Speak voice="WOMAN" language="en-US">
        Please hold while I transfer you to a human agent.
    </Speak>
    <Dial>{agent_number}</Dial>
</Response>"""
            print(f"[ANSWER] Transferring to: {agent_number}")
            print(f"[ANSWER] Returning Dial XML")
            print("[ANSWER] ========== ANSWER XML END (TRANSFER) ==========\n")

            # Clean up transfer flag
            call_info["transfer_requested"] = False
            call_info["status"] = "transferred"

            return HTMLResponse(content=xml_content, media_type="application/xml")

    # Normal flow: Return Stream XML for bot conversation
    print(f"[ANSWER] Normal call flow - returning Stream XML")

    # Log call details
    if call_uuid:
        if parsed_body_data:
            print(f"[ANSWER] Body data: {parsed_body_data}")

    try:
        # Get the server host and protocol using helper function
        # This ensures we use PUBLIC_URL if configured
        host, protocol = get_host_and_protocol(request)

        # Get base WebSocket URL (Vobiz uses wss:// protocol)
        base_ws_url = get_websocket_url(host)

        # Add query parameters to WebSocket URL
        query_params = []

        # Add serviceHost for production
        env = os.getenv("ENV", "local").lower()
        if env == "production":
            agent_name = os.getenv("AGENT_NAME")
            org_name = os.getenv("ORGANIZATION_NAME")
            service_host = f"{agent_name}.{org_name}"
            query_params.append(f"serviceHost={service_host}")

        if call_uuid:
            query_params.append(f"call_uuid={call_uuid}")

        # Add body data if available
        if parsed_body_data:
            body_json = json.dumps(parsed_body_data)
            body_encoded = base64.b64encode(body_json.encode("utf-8")).decode("utf-8")
            query_params.append(f"body={body_encoded}")

        # Construct final WebSocket URL with query parameters
        if query_params:
            ws_url = f"{base_ws_url}?{'&amp;'.join(query_params)}"
        else:
            ws_url = base_ws_url

        # Log the WebSocket URL for debugging
        print(f"[INFO] WebSocket URL being sent to Vobiz: {ws_url}")
        print(f"[INFO] Host: {host}, Environment: {env}")

        # Generate XML response for Vobiz
        enable_recording = os.getenv("ENABLE_RECORDING", "false").lower() == "true"
        max_recording_length = os.getenv("MAX_RECORDING_LENGTH", "3600")

        # Build Record element only if explicitly enabled and non-blocking (redirect="false")
        record_element = ""
        if enable_recording:
            record_element = f'\n    <Record fileFormat="wav" maxLength="{max_recording_length}" recordSession="true" redirect="false" callbackUrl="{protocol}://{host}/recording-ready" callbackMethod="POST" />'

        vobiz_encoding = os.getenv("VOBIZ_ENCODING", "audio/x-mulaw")
        vobiz_rate = int(os.getenv("VOBIZ_SAMPLE_RATE", "8000"))
        vobiz_content_type = f"{vobiz_encoding};rate={vobiz_rate}"
        print(f"[INFO] Vobiz wire format: {vobiz_content_type}")

        xml_content = f"""<?xml version="1.0" encoding="UTF-8"?>
<Response>{record_element}
    <Stream bidirectional="true" contentType="{vobiz_content_type}" keepCallAlive="true">{ws_url}</Stream>
</Response>"""

        print(f"[DEBUG] XML Response:\n{xml_content}")
        print("[ANSWER] ========== ANSWER XML END (STREAM) ==========\n")

        return HTMLResponse(content=xml_content, media_type="application/xml")

    except Exception as e:
        print(f"Error generating answer XML: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to generate XML: {str(e)}")




@app.api_route("/gather-language", methods=["GET", "POST"])
async def gather_language(
    request: Request,
    CallUUID: str = Query(None),
    call_uuid: str = Query(None),
    Digits: str = Query(None),
    digits: str = Query(None),
) -> HTMLResponse:
    """Handles DTMF keypad language selection gathered by Vobiz from the phone handset."""
    print("\n[IVR GATHER] ========== GATHER LANGUAGE CALLBACK ==========")

    resolved_call_uuid = CallUUID or call_uuid or request.query_params.get("CallUUID") or request.query_params.get("call_uuid")
    resolved_digits = Digits or digits or request.query_params.get("Digits") or request.query_params.get("digits")

    if request.method == "POST":
        try:
            form = await request.form()
            resolved_call_uuid = resolved_call_uuid or form.get("CallUUID") or form.get("call_uuid")
            resolved_digits = resolved_digits or form.get("Digits") or form.get("digits")
        except Exception:
            pass

    digits_str = str(resolved_digits or "").strip()
    print(f"[IVR GATHER] Call UUID: {resolved_call_uuid}, Digits: '{digits_str}'")

    # Map DTMF digits to language: 1 -> mr (Marathi), 2 -> hi (Hindi), 3 -> en (English)
    if digits_str == "1":
        selected_lang = "mr"
    elif digits_str == "2":
        selected_lang = "hi"
    elif digits_str == "3":
        selected_lang = "en"
    else:
        selected_lang = "en"

    print(f"[IVR GATHER] Selected language: '{selected_lang}' for call {resolved_call_uuid}")

    host, protocol = get_host_and_protocol(request)
    base_ws_url = get_websocket_url(host)

    query_params = []
    if resolved_call_uuid:
        query_params.append(f"call_uuid={resolved_call_uuid}")
    query_params.append(f"lang={selected_lang}")

    ws_url = f"{base_ws_url}?{'&amp;'.join(query_params)}"

    vobiz_encoding = os.getenv("VOBIZ_ENCODING", "audio/x-mulaw")
    vobiz_rate = int(os.getenv("VOBIZ_SAMPLE_RATE", "8000"))
    vobiz_content_type = f"{vobiz_encoding};rate={vobiz_rate}"

    # Note: Call recording is already initiated in /answer with recordSession="true".
    # Do NOT emit <Record> here to avoid generating duplicate recording files.
    xml_content = f"""<?xml version="1.0" encoding="UTF-8"?>
<Response>
    <Stream bidirectional="true" contentType="{vobiz_content_type}" keepCallAlive="true">{ws_url}</Stream>
</Response>"""

    print(f"[IVR GATHER] Returning Stream XML with lang={selected_lang}:\n{xml_content}")
    print("[IVR GATHER] ========== GATHER LANGUAGE END ==========\n")
    return HTMLResponse(content=xml_content, media_type="application/xml")


@app.api_route("/recording-finished", methods=["GET", "POST"])
async def recording_finished(request: Request) -> HTMLResponse:
    """Called by Vobiz when recording stops"""
    print("\n[RECORDING] ========== RECORDING FINISHED ==========")

    # Vobiz sends form data, not JSON
    data = await request.form()

    recording_url = data.get("RecordUrl")
    duration = data.get("RecordingDuration")
    duration_ms = data.get("RecordingDurationMs")
    recording_id = data.get("RecordingID")
    call_uuid = data.get("CallUUID")
    recording_start_ms = data.get("RecordingStartMs")
    recording_end_ms = data.get("RecordingEndMs")
    recording_end_reason = data.get("RecordingEndReason")

    time_str = datetime.now(_IST).strftime("%Y-%m-%d_%H-%M-%S")
    if call_uuid and recording_id:
        recording_filename = f"{time_str}_{call_uuid}_{recording_id}.mp3"
    elif recording_id:
        recording_filename = f"{time_str}_{recording_id}.mp3"
    elif call_uuid:
        recording_filename = f"{time_str}_{call_uuid}.mp3"
    else:
        recording_filename = f"{time_str}_unknown.mp3"

    print(f"[RECORDING] File Name: {recording_filename}")
    print(f"[RECORDING] Recording ID: {recording_id}")
    print(f"[RECORDING] Recording URL: {recording_url}")
    print(f"[RECORDING] Duration: {duration} seconds ({duration_ms} ms)")
    print(f"[RECORDING] Call UUID: {call_uuid}")
    print(f"[RECORDING] End Reason: {recording_end_reason}")
    print(f"[RECORDING] Start Time: {recording_start_ms}")
    print(f"[RECORDING] End Time: {recording_end_ms}")

    # Store recording ID in active_calls for easy lookup
    if call_uuid and call_uuid in active_calls:
        active_calls[call_uuid]["recording_id"] = recording_id
        active_calls[call_uuid]["recording_url"] = recording_url
        active_calls[call_uuid]["recording_filename"] = recording_filename
        print(f"[RECORDING] [OK] Stored recording ID {recording_id} for call {call_uuid}")
    else:
        print(f"[RECORDING] [WARN]  Call {call_uuid} not found in active_calls (may have ended)")

    print(f"\n========================================================")
    print(f"🎙️  CURRENT RECORDING FILE: {recording_filename}")
    print(f"========================================================\n")
    print("[RECORDING] ========== RECORDING FINISHED END ==========\n")

    # Return empty XML response
    return HTMLResponse(content="<Response></Response>", media_type="application/xml")


@app.api_route("/recording-ready", methods=["GET", "POST"])
async def recording_ready(request: Request) -> HTMLResponse:
    """Called by Vobiz when recording file is ready to download (via callbackUrl)"""
    print("\n[RECORDING CALLBACK] ========== RECORDING FILE READY ==========")

    # Vobiz sends form data
    data = await request.form()

    recording_url = data.get("RecordUrl")
    recording_id = data.get("RecordingID")
    call_uuid = data.get("CallUUID")

    if call_uuid and call_uuid in active_calls and active_calls[call_uuid].get("recording_filename"):
        recording_filename = active_calls[call_uuid]["recording_filename"]
    else:
        time_str = datetime.now(_IST).strftime("%Y-%m-%d_%H-%M-%S")
        if call_uuid and recording_id:
            recording_filename = f"{time_str}_{call_uuid}_{recording_id}.mp3"
        elif recording_id:
            recording_filename = f"{time_str}_{recording_id}.mp3"
        elif call_uuid:
            recording_filename = f"{time_str}_{call_uuid}.mp3"
        else:
            recording_filename = f"{time_str}_unknown.mp3"

    if call_uuid and call_uuid in active_calls:
        active_calls[call_uuid]["recording_filename"] = recording_filename

    print(f"[RECORDING CALLBACK] Recording file is ready for download!")
    print(f"[RECORDING CALLBACK] File Name: {recording_filename}")
    print(f"[RECORDING CALLBACK] URL: {recording_url}")
    print(f"[RECORDING CALLBACK] Recording ID: {recording_id}")
    print(f"[RECORDING CALLBACK] Call UUID: {call_uuid}")

    # Auto-download the recording file with authentication
    if recording_url and recording_id:
        try:
            # Create recordings directory if it doesn't exist
            os.makedirs("recordings", exist_ok=True)

            # Get Vobiz credentials for authenticated download
            auth_id = os.getenv("VOBIZ_AUTH_ID")
            auth_token = os.getenv("VOBIZ_AUTH_TOKEN")

            headers = {
                "X-Auth-ID": auth_id,
                "X-Auth-Token": auth_token,
            }

            print(f"[RECORDING CALLBACK] Downloading recording...")

            async with aiohttp.ClientSession() as session:
                async with session.get(recording_url, headers=headers) as resp:
                    if resp.status == 200:
                        audio_data = await resp.read()

                        # Detect actual format from headers: RIFF header indicates a WAV file
                        is_wav = audio_data[:4] == b"RIFF"
                        base_name = os.path.splitext(recording_filename)[0]
                        saved_filename = f"{base_name}.wav" if is_wav else f"{base_name}.mp3"
                        filepath = f"recordings/{saved_filename}"
                        with open(filepath, "wb") as f:
                            f.write(audio_data)

                        # Auto-mix 2-channel stereo telephony recording so both User (Left) & Bot (Right) are heard on all speakers.
                        # Overwrites filepath directly so only 1 balanced recording file is kept per call.
                        if is_wav:
                            try:
                                import wave
                                import numpy as np
                                with wave.open(filepath, "rb") as w:
                                    nch = w.getnchannels()
                                    nframes = w.getnframes()
                                    fr = w.getframerate()
                                    raw = w.readframes(nframes)
                                if nch == 2:
                                    arr = np.frombuffer(raw, dtype=np.int16)
                                    u = arr[0::2].astype(np.float32) * 1.5  # Channel 0: Caller/User (boosted)
                                    b = arr[1::2].astype(np.float32)        # Channel 1: Bot/Assistant
                                    mixed = np.clip((u + b) * 0.6, -32767, 32767).astype(np.int16)
                                    with wave.open(filepath, "wb") as mw:
                                        mw.setnchannels(1)
                                        mw.setsampwidth(2)
                                        mw.setframerate(fr)
                                        mw.writeframes(mixed.tobytes())
                                    print(f"🎙️  Created balanced mixed audio (User + Bot): {filepath}")
                            except Exception as mix_err:
                                print(f"[WARN] Failed to auto-mix recording channels: {mix_err}")

                        abs_filepath = os.path.abspath(filepath)
                        file_size = os.path.getsize(filepath)
                        print(f"\n========================================================")
                        print(f"🎙️  RECORDING DOWNLOADED SUCCESSFULLY!")
                        print(f"📄  File Name: {saved_filename}")
                        print(f"📁  Saved At:  {abs_filepath}")
                        print(f"📦  File Size: {file_size:,} bytes")
                        print(f"========================================================\n")
                    else:
                        print(f"[RECORDING CALLBACK] [FAIL] Download failed: HTTP {resp.status}")
                        error_text = await resp.text()
                        print(f"[RECORDING CALLBACK] Error: {error_text}")
        except Exception as e:
            print(f"[RECORDING CALLBACK] [FAIL] Error downloading recording: {e}")
            import traceback
            print(f"[RECORDING CALLBACK] Traceback:\n{traceback.format_exc()}")

    print("[RECORDING CALLBACK] ========== RECORDING FILE READY END ==========\n")

    # Return empty XML response
    return HTMLResponse(content="<Response></Response>", media_type="application/xml")


@app.post("/transfer-to-human")
async def transfer_to_human(request: Request) -> HTMLResponse:
    """Return XML to transfer call to a human agent"""
    print("\n[TRANSFER] ========== TRANSFER TO HUMAN ==========")

    agent_number = os.getenv("TRANSFER_AGENT_NUMBER")
    if not agent_number:
        raise HTTPException(
            status_code=500,
            detail="TRANSFER_AGENT_NUMBER not configured in .env",
        )

    print(f"[TRANSFER] Transferring call to human agent: {agent_number}")

    # XML to transfer call to human
    xml_content = f"""<?xml version="1.0" encoding="UTF-8"?>
<Response>
    <Speak voice="WOMAN" language="en-US">
        Please hold while I transfer you to a human agent.
    </Speak>
    <Dial>{agent_number}</Dial>
</Response>"""

    print(f"[TRANSFER] Returning transfer XML")
    print("[TRANSFER] ========== TRANSFER TO HUMAN END ==========\n")

    return HTMLResponse(content=xml_content, media_type="application/xml")


@app.post("/initiate-transfer")
async def initiate_transfer(request: Request) -> JSONResponse:
    """Trigger call transfer via Vobiz API"""
    print("\n[TRANSFER] ========== INITIATE TRANSFER ==========")

    data = await request.json()
    call_uuid = data.get("call_uuid")

    if not call_uuid:
        raise HTTPException(status_code=400, detail="Missing 'call_uuid' in request body")

    # Check if call exists in active_calls
    if call_uuid not in active_calls:
        raise HTTPException(status_code=404, detail=f"Call {call_uuid} not found in active calls")

    call_info = active_calls[call_uuid]

    # Mark call as transferring
    call_info["status"] = "transferring"
    print(f"[TRANSFER] Marked call {call_uuid} as transferring")

    # Get Vobiz credentials
    auth_id = os.getenv("VOBIZ_AUTH_ID")
    auth_token = os.getenv("VOBIZ_AUTH_TOKEN")

    # Get PUBLIC_URL for transfer endpoint
    public_url = os.getenv("PUBLIC_URL")
    if not public_url:
        raise HTTPException(status_code=500, detail="PUBLIC_URL not configured in .env")

    # Construct transfer URL
    if public_url.startswith("http://") or public_url.startswith("https://"):
        transfer_url = f"{public_url}/transfer-to-human"
    else:
        transfer_url = f"https://{public_url}/transfer-to-human"

    print(f"[TRANSFER] Call UUID: {call_uuid}")
    print(f"[TRANSFER] Transfer URL: {transfer_url}")

    # Vobiz Transfer API endpoint
    vobiz_url = f"https://api.vobiz.ai/api/v1/Account/{auth_id}/Call/{call_uuid}/"

    headers = {
        "X-Auth-ID": auth_id,
        "X-Auth-Token": auth_token,
        "Content-Type": "application/json"
    }

    transfer_data = {
        "legs": "aleg",  # Transfer the caller (A leg)
        "aleg_url": transfer_url,
        "aleg_method": "POST"
    }

    print(f"[TRANSFER] Calling Vobiz Transfer API...")
    print(f"[TRANSFER] URL: {vobiz_url}")
    print(f"[TRANSFER] Data: {json.dumps(transfer_data, indent=2)}")
    print(f"[TRANSFER] NOTE: Transfer API should close Stream and fetch new XML from {transfer_url}")

    try:
        async with aiohttp.ClientSession() as session:
            async with session.post(vobiz_url, headers=headers, json=transfer_data) as resp:
                response_text = await resp.text()
                print(f"[TRANSFER] Vobiz Response Status: {resp.status}")
                print(f"[TRANSFER] Vobiz Response Body: {response_text}")

                if resp.status == 202:  # 202 Accepted
                    result = json.loads(response_text)
                    print(f"[TRANSFER] [OK] Transfer API call successful!")
                    print(f"[TRANSFER] Vobiz should now fetch XML from {transfer_url}")
                    print("[TRANSFER] ========== INITIATE TRANSFER END ==========\n")

                    return JSONResponse({
                        "status": "transfer_initiated",
                        "call_uuid": call_uuid,
                        "transfer_url": transfer_url,
                        "vobiz_response": result
                    })
                else:
                    print(f"[TRANSFER] [FAIL] Transfer failed!")
                    print("[TRANSFER] ========== INITIATE TRANSFER END (FAILED) ==========\n")
                    raise HTTPException(
                        status_code=resp.status,
                        detail=f"Vobiz transfer failed: {response_text}"
                    )

    except Exception as e:
        print(f"[TRANSFER] [FAIL] Error during transfer: {e}")
        import traceback
        print(f"[TRANSFER] Traceback:\n{traceback.format_exc()}")
        print("[TRANSFER] ========== INITIATE TRANSFER END (ERROR) ==========\n")
        raise HTTPException(status_code=500, detail=f"Transfer error: {str(e)}")


@app.get("/active-calls")
async def get_active_calls() -> JSONResponse:
    """List all currently active calls"""
    print("[ACTIVE CALLS] Fetching active calls list")

    # Create a serializable version of active_calls (excluding websocket objects)
    calls_info = {}
    for call_uuid, call_data in active_calls.items():
        calls_info[call_uuid] = {
            "status": call_data.get("status"),
            "started_at": call_data.get("started_at"),
            "path": call_data.get("path"),
            "recording_id": call_data.get("recording_id"),  # Include recording ID if available
            "recording_url": call_data.get("recording_url"),  # Include recording URL if available
            "recording_filename": call_data.get("recording_filename"),  # Include recording filename if available
            # Exclude 'websocket' as it's not JSON serializable
        }

    return JSONResponse({
        "active_calls": list(active_calls.keys()),
        "count": len(active_calls),
        "calls": calls_info
    })


async def handle_vobiz_websocket(
    websocket: WebSocket,
    path: str,
    body: str = None,
    serviceHost: str = None,
):
    """Common handler for Vobiz WebSocket connections on any path."""
    print("[DEBUG] ========================================")
    print(f"[DEBUG] WebSocket connection attempt on path: {path}")
    print(f"[DEBUG] Client: {websocket.client}")
    print(f"[DEBUG] Headers: {dict(websocket.headers)}")
    print(f"[DEBUG] Query params - body: {body}, serviceHost: {serviceHost}")
    print("[DEBUG] ========================================")

    try:
        await websocket.accept()
        print("[SUCCESS] WebSocket connection accepted for outbound call")
    except Exception as e:
        print(f"[ERROR] Failed to accept WebSocket connection: {e}")
        raise

    # Decode body parameter if provided
    body_data = {}
    if body:
        try:
            # Base64 decode the JSON (it was base64-encoded in the answer endpoint)
            decoded_json = base64.b64decode(body).decode("utf-8")
            body_data = json.loads(decoded_json)
            print(f"Decoded body data: {body_data}")
        except Exception as e:
            print(f"Error decoding body parameter: {e}")
    else:
        print("No body parameter received")

    call_uuid = None

    try:
        print("[DEBUG] Starting bot initialization...")

        # Do NOT call parse_telephony_websocket(websocket) here -- it consumes
        # the initial handshake messages and leaves the socket "empty" for
        # the Pipecat transport. bot.py uses parse_vobiz_start() instead,
        # which captures the negotiated mediaFormat AND the stream/call IDs.
        call_uuid = (
            websocket.query_params.get("call_uuid")
            or websocket.query_params.get("call_id")
        )
        stream_id = None

        if call_uuid:
            # Update or create entry in active_calls with WebSocket reference
            if call_uuid in active_calls:
                # Update existing entry (from /start pre-registration)
                active_calls[call_uuid]["status"] = "active"
                active_calls[call_uuid]["websocket"] = websocket
                active_calls[call_uuid]["path"] = path
                print(f"[CALL] [OK] Updated existing call {call_uuid} with WebSocket")
            else:
                # Create new entry
                active_calls[call_uuid] = {
                    "status": "active",
                    "started_at": datetime.now().isoformat(),
                    "path": path,
                    "websocket": websocket,
                    "transfer_requested": False
                }
                print(f"[CALL] [OK] Created new call entry for {call_uuid}")

            print(f"[CALL] Active calls count: {len(active_calls)}")
        else:
            print("[CALL] [WARN]  No call UUID found in URL query params")

        # Create runner arguments and run the bot
        runner_args = WebSocketRunnerArguments(websocket=websocket)
        runner_args.handle_sigint = False

        print("[DEBUG] Calling bot function...")
        # We pass call_id if we have it, but we let stream_id be None so bot/transport can find it from the stream
        await bot(runner_args, call_id=call_uuid, stream_id=stream_id)

        print("[DEBUG] Bot function completed")

    except Exception as e:
        print(f"[ERROR] Error in WebSocket endpoint: {e}")
        import traceback
        print(f"[ERROR] Traceback:\n{traceback.format_exc()}")
        try:
            await websocket.close()
        except:
            pass
    finally:
        # Remove call from active_calls when WebSocket closes
        # BUT: Don't remove if call is being transferred (status == "transferring")
        if call_uuid and call_uuid in active_calls:
            call_status = active_calls[call_uuid].get("status", "active")
            if call_status == "transferring":
                print(f"[CALL] [XFER] Call {call_uuid} is being transferred - keeping in active_calls")
                # Remove websocket reference but keep call record for transfer
                active_calls[call_uuid]["websocket"] = None
            else:
                # Normal call end - remove completely
                del active_calls[call_uuid]
                print(f"[CALL] [END] Removed call UUID: {call_uuid}")
                print(f"[CALL] Active calls count: {len(active_calls)}")


# Register WebSocket endpoints for common paths Vobiz might use
@app.websocket("/ws")
async def websocket_ws(
    websocket: WebSocket,
    body: str = Query(None),
    serviceHost: str = Query(None),
):
    """Handle WebSocket connection at /ws path."""
    await handle_vobiz_websocket(websocket, "/ws", body, serviceHost)


@app.websocket("/")
async def websocket_root(
    websocket: WebSocket,
    body: str = Query(None),
    serviceHost: str = Query(None),
):
    """Handle WebSocket connection at root path."""
    await handle_vobiz_websocket(websocket, "/", body, serviceHost)


@app.websocket("/voice/ws")
async def websocket_voice_ws(
    websocket: WebSocket,
    body: str = Query(None),
    serviceHost: str = Query(None),
):
    """Handle WebSocket connection at /voice/ws path to match user XML."""
    await handle_vobiz_websocket(websocket, "/voice/ws", body, serviceHost)


@app.websocket("/stream")
async def websocket_stream(
    websocket: WebSocket,
    body: str = Query(None),
    serviceHost: str = Query(None),
):
    """Handle WebSocket connection at /stream path."""
    await handle_vobiz_websocket(websocket, "/stream", body, serviceHost)


# ----------------- OBSERVABILITY & EVALS API ----------------- #

from evals.store import (
    get_all_calls_summary,
    get_latest_scorecard,
    get_scorecard,
    get_telemetry,
)


@app.get("/evals/latest")
async def get_latest_eval():
    """Returns the most recent call quality scorecard."""
    data = get_latest_scorecard()
    if not data:
        return JSONResponse({"error": "No scorecards generated yet"}, status_code=404)
    return JSONResponse(data)


@app.get("/evals/summary")
async def get_evals_summary(limit: int = 50):
    """Returns global aggregate statistics across all recorded calls."""
    summary = get_all_calls_summary(limit=limit)
    return JSONResponse(summary)


@app.get("/evals/{call_id}")
async def get_call_eval(call_id: str):
    """Returns evaluation scorecard for a specific call."""
    data = get_scorecard(call_id)
    if not data:
        return JSONResponse({"error": f"Evaluation for call {call_id} not found"}, status_code=404)
    return JSONResponse(data)


@app.get("/telemetry/{call_id}")
async def get_call_telemetry(call_id: str):
    """Returns detailed turn-by-turn latency telemetry for a specific call."""
    data = get_telemetry(call_id)
    if not data:
        return JSONResponse({"error": f"Telemetry for call {call_id} not found"}, status_code=404)
    return JSONResponse(data)


# ----------------- Main ----------------- #


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860)
