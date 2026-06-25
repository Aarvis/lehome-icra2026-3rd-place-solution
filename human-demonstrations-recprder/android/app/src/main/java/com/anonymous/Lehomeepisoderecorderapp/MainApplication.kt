package com.anonymous.Lehomeepisoderecorderapp

import android.app.Application

class MainApplication : Application() {
  lateinit var controller: CameraBridgeController
    private set

  lateinit var server: CompanionHttpServer
    private set

  override fun onCreate() {
    super.onCreate()
    controller = CameraBridgeController(this)
    server = CompanionHttpServer(controller)
    server.startServer()
  }
}
