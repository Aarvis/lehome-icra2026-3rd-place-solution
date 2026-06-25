package com.anonymous.Lehomeepisoderecorderapp

import android.Manifest
import android.content.pm.PackageManager
import android.os.Bundle
import android.view.WindowManager
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import com.anonymous.Lehomeepisoderecorderapp.databinding.ActivityMainBinding

class MainActivity : AppCompatActivity() {
  private lateinit var binding: ActivityMainBinding
  private val bridgeApp by lazy { application as MainApplication }

  private val permissionLauncher =
    registerForActivityResult(ActivityResultContracts.RequestPermission()) {
      updateStatus()
    }

  override fun onCreate(savedInstanceState: Bundle?) {
    super.onCreate(savedInstanceState)
    binding = ActivityMainBinding.inflate(layoutInflater)
    setContentView(binding.root)

    window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)

    bridgeApp.controller.setStatusListener {
      runOnUiThread(::updateStatus)
    }

    binding.permissionButton.setOnClickListener {
      permissionLauncher.launch(Manifest.permission.CAMERA)
    }

    binding.restartServerButton.setOnClickListener {
      bridgeApp.server.restartServer()
      updateStatus()
    }

    if (
      ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) !=
        PackageManager.PERMISSION_GRANTED
    ) {
      permissionLauncher.launch(Manifest.permission.CAMERA)
    }

    updateStatus()
  }

  override fun onDestroy() {
    super.onDestroy()
    bridgeApp.controller.setStatusListener(null)
  }

  private fun updateStatus() {
    val permissionGranted = ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) ==
      PackageManager.PERMISSION_GRANTED

    binding.permissionButton.isEnabled = !permissionGranted
    binding.permissionButton.alpha = if (permissionGranted) 0.55f else 1f
    binding.statusText.text = bridgeApp.controller.buildStatusSummary()
  }
}
