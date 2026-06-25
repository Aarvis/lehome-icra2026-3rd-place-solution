package com.anonymous.Lehomeepisoderecorderapp

import fi.iki.elonen.NanoHTTPD
import org.json.JSONObject

class CompanionHttpServer(private val controller: CameraBridgeController) :
  NanoHTTPD("127.0.0.1", CameraBridgeController.SERVER_PORT) {

  fun startServer() {
    if (!isAlive) {
      start(SOCKET_READ_TIMEOUT, false)
    }
  }

  fun restartServer() {
    stop()
    startServer()
  }

  override fun serve(session: IHTTPSession): Response {
    return try {
      when {
        session.method == Method.GET && session.uri == "/api/health" -> jsonResponse(
          JSONObject().put("ok", true)
        )
        session.method == Method.GET && session.uri == "/api/info" -> jsonResponse(
          controller.buildInfoJson()
        )
        session.method == Method.POST && session.uri == "/api/preview/start" -> {
          val body = readJsonBody(session)
          jsonResponse(
            controller.startPreview(
              cameraId = body.getString("cameraId"),
              sizeKey = body.optString("sizeKey", "auto"),
              requestedFps = body.optInt("fps", 30),
            )
          )
        }
        session.method == Method.POST && session.uri == "/api/preview/stop" -> jsonResponse(
          controller.stopPreview()
        )
        session.method == Method.GET && session.uri == "/api/stream.h264" -> {
          newChunkedResponse(
            Response.Status.OK,
            "application/octet-stream",
            controller.getEncodedBroadcaster().createStreamInputStream()
          ).apply {
            addHeader("Cache-Control", "no-store")
          }
        }
        else -> jsonResponse(
          JSONObject().put("error", "Not found"),
          Response.Status.NOT_FOUND
        )
      }
    } catch (error: Exception) {
      jsonResponse(
        JSONObject().put("error", error.message ?: "Request failed"),
        Response.Status.INTERNAL_ERROR
      )
    }
  }

  private fun readJsonBody(session: IHTTPSession): JSONObject {
    val files = HashMap<String, String>()
    session.parseBody(files)
    val body = files["postData"] ?: "{}"
    return JSONObject(body)
  }

  private fun jsonResponse(payload: JSONObject, status: Response.Status = Response.Status.OK): Response {
    return newFixedLengthResponse(status, "application/json", payload.toString()).apply {
      addHeader("Cache-Control", "no-store")
    }
  }
}
