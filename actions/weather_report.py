import webbrowser
from urllib.parse import quote_plus
import requests
from memory.config_manager import load_api_keys


def weather_action(
    parameters: dict,
    player=None,
    session_memory=None,
) -> str:
    city     = parameters.get("city")
    when     = parameters.get("time", "today")  

    if not city or not isinstance(city, str) or not city.strip():
        msg = "Sir, the city is missing for the weather report."
        _log(msg, player)
        return msg

    city = city.strip()
    when = (when or "today").strip()
    
    api_key = load_api_keys().get("openweathermap_api_key")

    if api_key:
        try:
            # Basic OpenWeatherMap current weather call
            geo_url = f"http://api.openweathermap.org/geo/1.0/direct?q={quote_plus(city)}&limit=1&appid={api_key}"
            geo_resp = requests.get(geo_url, timeout=5)
            if geo_resp.status_code == 200 and geo_resp.json():
                loc = geo_resp.json()[0]
                lat, lon = loc['lat'], loc['lon']
                weather_url = f"https://api.openweathermap.org/data/2.5/weather?lat={lat}&lon={lon}&appid={api_key}&units=metric"
                w_resp = requests.get(weather_url, timeout=5)
                if w_resp.status_code == 200:
                    data = w_resp.json()
                    temp = data['main']['temp']
                    desc = data['weather'][0]['description']
                    msg = f"The weather in {city} is {temp}°C with {desc}."
                    _log(msg, player)
                    if player:
                        player.show_content("Weather Report", msg)
                    return msg
        except Exception as e:
            _log(f"OpenWeatherMap failed: {e}, falling back to browser.", player)

    # Fallback to browser
    search_query  = f"weather in {city} {when}"
    url           = f"https://www.google.com/search?q={quote_plus(search_query)}"

    try:
        opened = webbrowser.open(url)
        if not opened:
            raise RuntimeError("webbrowser.open returned False")
    except Exception as e:
        msg = f"Sir, I couldn't open the browser for the weather report: {e}"
        _log(msg, player)
        return msg

    msg = f"Showing the weather for {city}, {when}, sir."
    _log(msg, player)

    if session_memory:
        try:
            session_memory.set_last_search(query=search_query, response=msg)
        except Exception:
            pass

    return msg


def _log(message: str, player=None) -> None:
    print(f"[Weather] {message}")
    if player:
        try:
            player.write_log(f"JARVIS: {message}")
        except Exception:
            pass


# ── Tool declaration (auto-discovered by core/action_loader.py) ──────────────
TOOL = {
    "name": "weather_report",
    "description": "Gives the weather report to user",
    "parameters": {
        "type": "OBJECT",
        "properties": {
            "city": {
                "type": "STRING",
                "description": "City name"
            },
            "time": {
                "type": "STRING",
                "description": "Time frame"
            }
        },
        "required": [
            "city"
        ]
    },
    "handler": weather_action,
}
