package com.anonymous.Lehomeepisoderecorderapp

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.params.StreamConfigurationMap
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaFormat
import android.os.Build
import android.os.Handler
import android.os.HandlerThread
import android.util.Range
import android.util.Size
import android.util.SizeF
import android.view.Surface
import androidx.core.content.ContextCompat
import org.json.JSONArray
import org.json.JSONObject
import java.nio.ByteBuffer
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import kotlin.math.abs
import kotlin.math.max

data class ResolutionDescriptor(
  val key: String,
  val label: String,
  val width: Int?,
  val height: Int?,
  val fpsOptions: List<Int>,
)

data class CameraDescriptor(
  val id: String,
  val facing: String,
  val label: String,
  val sizes: List<ResolutionDescriptor>,
)

data class ActivePreview(
  val cameraId: String,
  val fps: Int,
  val sizeKey: String,
)

private data class EncoderResources(
  val codec: MediaCodec,
  val surface: Surface,
)

class CameraBridgeController(private val appContext: Context) {
  companion object {
    const val SERVER_PORT = 37337
  }

  private val cameraManager = appContext.getSystemService(CameraManager::class.java)
  private val encodedBroadcaster = EncodedStreamBroadcaster()
  private val frameCounter = AtomicLong(0)
  private val cameraThread = HandlerThread("lehome-camera-bridge").apply { start() }
  private val cameraHandler = Handler(cameraThread.looper)
  private val encoderRunning = AtomicBoolean(false)

  @Volatile
  private var statusListener: (() -> Unit)? = null

  @Volatile
  private var activePreview: ActivePreview? = null

  @Volatile
  private var cameraDevice: CameraDevice? = null

  @Volatile
  private var captureSession: CameraCaptureSession? = null

  @Volatile
  private var encoder: MediaCodec? = null

  @Volatile
  private var encoderSurface: Surface? = null

  @Volatile
  private var encoderDrainThread: Thread? = null

  fun setStatusListener(listener: (() -> Unit)?) {
    statusListener = listener
  }

  fun hasCameraPermission(): Boolean {
    return ContextCompat.checkSelfPermission(appContext, Manifest.permission.CAMERA) ==
      PackageManager.PERMISSION_GRANTED
  }

  fun buildStatusSummary(): String {
    val cameras = listCameras()
    val current = activePreview
    return buildString {
      appendLine("USB bridge server: http://127.0.0.1:$SERVER_PORT")
      appendLine("Phone model: ${Build.MODEL}")
      appendLine("Camera permission: ${if (hasCameraPermission()) "granted" else "missing"}")
      appendLine("Available cameras: ${cameras.size}")
      appendLine(
        if (current == null) {
          "Preview state: idle"
        } else {
          "Preview state: ${current.cameraId} / ${current.sizeKey} / ${current.fps} FPS"
        }
      )
      appendLine("Encoded frame count: ${frameCounter.get()}")
      appendLine()
      appendLine("Keep this app open and unlocked while the laptop site is streaming.")
    }.trim()
  }

  fun getEncodedBroadcaster(): EncodedStreamBroadcaster = encodedBroadcaster

  fun buildInfoJson(): JSONObject {
    val current = activePreview
    return JSONObject()
      .put("deviceModel", Build.MODEL)
      .put("permissionGranted", hasCameraPermission())
      .put("port", SERVER_PORT)
      .put(
        "preview",
        if (current == null) JSONObject.NULL else JSONObject()
          .put("cameraId", current.cameraId)
          .put("fps", current.fps)
          .put("sizeKey", current.sizeKey)
      )
      .put(
        "cameras",
        JSONArray().apply {
          listCameras().forEach { descriptor ->
            put(
              JSONObject()
                .put("id", descriptor.id)
                .put("facing", descriptor.facing)
                .put("label", descriptor.label)
                .put(
                  "sizes",
                  JSONArray().apply {
                    descriptor.sizes.forEach { size ->
                      put(
                        JSONObject()
                          .put("key", size.key)
                          .put("label", size.label)
                          .put("width", size.width ?: JSONObject.NULL)
                          .put("height", size.height ?: JSONObject.NULL)
                          .put("fpsOptions", JSONArray(size.fpsOptions))
                      )
                    }
                  }
                )
            )
          }
        }
      )
  }

  @Synchronized
  fun startPreview(cameraId: String, sizeKey: String, requestedFps: Int): JSONObject {
    if (!hasCameraPermission()) {
      throw IllegalStateException("Camera permission is not granted on the phone.")
    }

    val selectedSize = parseSize(sizeKey) ?: throw IllegalArgumentException("A recording resolution is required.")
    val fpsRange = chooseFpsRange(cameraId, requestedFps)
    val bitrate = chooseBitrate(selectedSize.width, selectedSize.height, requestedFps)

    stopPreviewResources()
    frameCounter.set(0)
    encodedBroadcaster.reset()

    try {
      val encoderResources = createEncoder(selectedSize, requestedFps, bitrate)
      val device = openCameraAwait(cameraId)
      val session = createCaptureSessionAwait(device, listOf(encoderResources.surface))
      val request = device.createCaptureRequest(CameraDevice.TEMPLATE_RECORD).apply {
        addTarget(encoderResources.surface)
        set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, fpsRange)
        set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_VIDEO)
        set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_ON)
        set(CaptureRequest.CONTROL_MODE, CaptureRequest.CONTROL_MODE_AUTO)
      }.build()

      session.setRepeatingRequest(request, null, cameraHandler)

      cameraDevice = device
      captureSession = session
      encoder = encoderResources.codec
      encoderSurface = encoderResources.surface
      activePreview = ActivePreview(cameraId = cameraId, fps = requestedFps, sizeKey = sizeKey)
      statusListener?.invoke()

      return JSONObject()
        .put("active", true)
        .put("cameraId", cameraId)
        .put("fps", requestedFps)
        .put("sizeKey", sizeKey)
    } catch (error: Exception) {
      stopPreviewResources()
      throw error
    }
  }

  @Synchronized
  fun stopPreview(): JSONObject {
    stopPreviewResources()
    activePreview = null
    statusListener?.invoke()
    return JSONObject().put("active", false)
  }

  fun listCameras(): List<CameraDescriptor> {
    val backCameras = cameraManager.cameraIdList.mapNotNull { cameraId ->
      val characteristics = cameraManager.getCameraCharacteristics(cameraId)
      val map = characteristics.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP) ?: return@mapNotNull null
      val facing = when (characteristics.get(CameraCharacteristics.LENS_FACING)) {
        CameraCharacteristics.LENS_FACING_FRONT -> "front"
        CameraCharacteristics.LENS_FACING_BACK -> "back"
        CameraCharacteristics.LENS_FACING_EXTERNAL -> "external"
        else -> "unknown"
      }
      if (facing != "back") {
        return@mapNotNull null
      }

      val fpsValues = characteristics
        .get(CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES)
        ?.map { it.upper }
        ?.filter { it in 24..60 }
        ?.distinct()
        ?.sorted()
        ?: listOf(30)
      val sensorSize = characteristics.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE)
      val focalLengths = characteristics.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)
      val focalLengthMm = focalLengths?.minOrNull()
      val equivalent35mm = computeEquivalent35mm(sensorSize, focalLengthMm)
      val horizontalFov = computeHorizontalFovDegrees(sensorSize, focalLengthMm)
      val minimumFocusDistance = characteristics.get(CameraCharacteristics.LENS_INFO_MINIMUM_FOCUS_DISTANCE) ?: 0f
      val highSpeedRangesBySize = getHighSpeedRangesBySize(map)

      val sizes = selectRelevantVideoSizes(map).map { size ->
        ResolutionDescriptor(
          key = "${size.width}x${size.height}",
          label = "${size.width} x ${size.height}",
          width = size.width,
          height = size.height,
          fpsOptions = buildFpsOptionsForSize(
            map = map,
            size = size,
            availableFps = fpsValues,
            highSpeedFps = highSpeedRangesBySize[sizeKey(size)] ?: emptyList(),
          ),
        )
      }

      CameraDescriptor(
        id = cameraId,
        facing = facing,
        label = buildLensLabel(
          equivalent35mm = equivalent35mm,
          horizontalFov = horizontalFov,
          minimumFocusDistance = minimumFocusDistance,
        ),
        sizes = sizes,
      )
    }
    return uniquifyCameraLabels(backCameras)
  }

  private fun stopPreviewResources() {
    encoderRunning.set(false)

    try {
      captureSession?.stopRepeating()
    } catch (_: Exception) {
    }

    try {
      captureSession?.close()
    } catch (_: Exception) {
    }
    captureSession = null

    try {
      cameraDevice?.close()
    } catch (_: Exception) {
    }
    cameraDevice = null

    try {
      encoder?.stop()
    } catch (_: Exception) {
    }

    try {
      encoder?.release()
    } catch (_: Exception) {
    }
    encoder = null

    try {
      encoderSurface?.release()
    } catch (_: Exception) {
    }
    encoderSurface = null

    encoderDrainThread?.join(800)
    encoderDrainThread = null

    encodedBroadcaster.reset()
  }

  private fun createEncoder(size: Size, requestedFps: Int, bitrate: Int): EncoderResources {
    val codec = MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_VIDEO_AVC)
    val format = MediaFormat.createVideoFormat(MediaFormat.MIMETYPE_VIDEO_AVC, size.width, size.height).apply {
      setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatSurface)
      setInteger(MediaFormat.KEY_FRAME_RATE, requestedFps)
      setInteger(MediaFormat.KEY_BIT_RATE, bitrate)
      setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 1)
      setInteger(MediaFormat.KEY_BITRATE_MODE, MediaCodecInfo.EncoderCapabilities.BITRATE_MODE_VBR)
      if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
        setInteger(MediaFormat.KEY_PREPEND_HEADER_TO_SYNC_FRAMES, 1)
      }
    }

    codec.configure(format, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
    val surface = codec.createInputSurface()
    codec.start()
    startEncoderDrainer(codec, size)
    return EncoderResources(codec = codec, surface = surface)
  }

  private fun startEncoderDrainer(codec: MediaCodec, size: Size) {
    encoderRunning.set(true)
    val drainThread = Thread {
      val bufferInfo = MediaCodec.BufferInfo()
      while (encoderRunning.get()) {
        try {
          when (val index = codec.dequeueOutputBuffer(bufferInfo, 10_000)) {
            MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
              encodedBroadcaster.updateConfig(
                EncodedStreamConfig(
                  codec = buildCodecString(codec.outputFormat),
                  width = size.width,
                  height = size.height,
                )
              )
            }

            MediaCodec.INFO_TRY_AGAIN_LATER -> Unit

            else -> {
              if (index >= 0) {
                val outputBuffer = codec.getOutputBuffer(index)
                if (outputBuffer != null && bufferInfo.size > 0) {
                  outputBuffer.position(bufferInfo.offset)
                  outputBuffer.limit(bufferInfo.offset + bufferInfo.size)
                  val frame = ByteArray(bufferInfo.size)
                  outputBuffer.get(frame)

                  if ((bufferInfo.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG) == 0) {
                    encodedBroadcaster.updateFrame(
                      frame = frame,
                      timestampUs = max(0L, bufferInfo.presentationTimeUs),
                      keyFrame = (bufferInfo.flags and MediaCodec.BUFFER_FLAG_KEY_FRAME) != 0,
                    )
                    frameCounter.incrementAndGet()
                  }
                }

                codec.releaseOutputBuffer(index, false)
              }
            }
          }
        } catch (_: Exception) {
          break
        }
      }
    }.apply {
      name = "lehome-encoder-drain"
      isDaemon = true
      start()
    }

    encoderDrainThread = drainThread
  }

  private fun openCameraAwait(cameraId: String): CameraDevice {
    val latch = CountDownLatch(1)
    var openedCamera: CameraDevice? = null
    var failure: Exception? = null

    if (ContextCompat.checkSelfPermission(appContext, Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
      throw IllegalStateException("Camera permission is not granted on the phone.")
    }

    cameraManager.openCamera(
      cameraId,
      object : CameraDevice.StateCallback() {
        override fun onOpened(camera: CameraDevice) {
          openedCamera = camera
          latch.countDown()
        }

        override fun onDisconnected(camera: CameraDevice) {
          failure = IllegalStateException("Camera was disconnected.")
          camera.close()
          latch.countDown()
        }

        override fun onError(camera: CameraDevice, error: Int) {
          failure = IllegalStateException("Camera open failed with error $error.")
          camera.close()
          latch.countDown()
        }
      },
      cameraHandler
    )

    if (!latch.await(10, TimeUnit.SECONDS)) {
      throw IllegalStateException("Timed out while opening the phone camera.")
    }

    return openedCamera ?: throw failure ?: IllegalStateException("Camera could not be opened.")
  }

  private fun createCaptureSessionAwait(camera: CameraDevice, surfaces: List<Surface>): CameraCaptureSession {
    val latch = CountDownLatch(1)
    var sessionResult: CameraCaptureSession? = null
    var failure: Exception? = null

    camera.createCaptureSession(
      surfaces,
      object : CameraCaptureSession.StateCallback() {
        override fun onConfigured(session: CameraCaptureSession) {
          sessionResult = session
          latch.countDown()
        }

        override fun onConfigureFailed(session: CameraCaptureSession) {
          failure = IllegalStateException("Camera capture session configuration failed.")
          latch.countDown()
        }
      },
      cameraHandler
    )

    if (!latch.await(10, TimeUnit.SECONDS)) {
      throw IllegalStateException("Timed out while configuring the phone camera session.")
    }

    return sessionResult ?: throw failure ?: IllegalStateException("Camera session could not be created.")
  }

  private fun buildCodecString(format: MediaFormat): String {
    val csd0 = format.getByteBuffer("csd-0") ?: return "avc1.640028"
    val sps = byteBufferToArray(csd0)
    val nal = stripStartCode(sps)

    if (nal.size >= 4) {
      return "avc1.%02X%02X%02X".format(nal[1].toInt() and 0xff, nal[2].toInt() and 0xff, nal[3].toInt() and 0xff)
    }

    return "avc1.640028"
  }

  private fun byteBufferToArray(buffer: ByteBuffer): ByteArray {
    val duplicate = buffer.duplicate()
    val bytes = ByteArray(duplicate.remaining())
    duplicate.get(bytes)
    return bytes
  }

  private fun stripStartCode(data: ByteArray): ByteArray {
    if (data.size >= 4 && data[0] == 0.toByte() && data[1] == 0.toByte() && data[2] == 0.toByte() && data[3] == 1.toByte()) {
      return data.copyOfRange(4, data.size)
    }

    if (data.size >= 3 && data[0] == 0.toByte() && data[1] == 0.toByte() && data[2] == 1.toByte()) {
      return data.copyOfRange(3, data.size)
    }

    return data
  }

  private fun chooseBitrate(width: Int, height: Int, fps: Int): Int {
    val pixelRate = width.toLong() * height.toLong() * fps.toLong()
    return when {
      pixelRate >= 3840L * 2160L * 30L -> 30_000_000
      pixelRate >= 1920L * 1080L * 60L -> 16_000_000
      pixelRate >= 1920L * 1080L * 30L -> 10_000_000
      pixelRate >= 1280L * 720L * 30L -> 6_000_000
      else -> 3_000_000
    }
  }

  private fun chooseFpsRange(cameraId: String, requestedFps: Int): Range<Int> {
    val characteristics = cameraManager.getCameraCharacteristics(cameraId)
    val ranges = characteristics.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES)
      ?.sortedWith(compareBy<Range<Int>> { if (it.contains(requestedFps)) 0 else 1 }.thenBy { abs(it.upper - requestedFps) })
      ?: return Range(requestedFps, requestedFps)
    return ranges.firstOrNull { it.contains(requestedFps) } ?: ranges.first()
  }

  private fun parseSize(sizeKey: String): Size? {
    val parts = sizeKey.split("x")
    if (parts.size != 2) {
      return null
    }

    val width = parts[0].toIntOrNull() ?: return null
    val height = parts[1].toIntOrNull() ?: return null
    return Size(width, height)
  }

  private fun selectRelevantVideoSizes(map: StreamConfigurationMap): List<Size> {
    return map.getOutputSizes(MediaCodec::class.java)
      ?.distinctBy { "${it.width}x${it.height}" }
      ?.sortedByDescending { it.width.toLong() * it.height.toLong() }
      ?: return emptyList()
  }

  private fun buildFpsOptionsForSize(
    map: StreamConfigurationMap,
    size: Size,
    availableFps: List<Int>,
    highSpeedFps: List<Int>,
  ): List<Int> {
    val minFrameDuration = map.getOutputMinFrameDuration(MediaCodec::class.java, size)
    val maxSupportedFps = if (minFrameDuration > 0L) {
      kotlin.math.floor(1_000_000_000.0 / minFrameDuration).toInt()
    } else {
      null
    }

    val fpsOptions = (availableFps + highSpeedFps)
      .filter { candidate -> candidate in 24..60 }
      .filter { candidate -> maxSupportedFps == null || candidate <= maxSupportedFps + 1 || candidate == 60 }
      .distinct()
      .sorted()

    if (fpsOptions.isNotEmpty()) {
      return fpsOptions
    }

    return listOfNotNull(
      maxSupportedFps?.let { candidate ->
        listOf(60, 30, 24).firstOrNull { fallback -> fallback <= candidate }
      } ?: 30
    )
  }

  private fun buildLensLabel(
    equivalent35mm: Double?,
    horizontalFov: Double?,
    minimumFocusDistance: Float,
  ): String {
    val baseLabel = when {
      minimumFocusDistance >= 8f -> "Macro"
      horizontalFov != null && horizontalFov >= 95.0 -> "Wide Angle"
      horizontalFov != null && horizontalFov <= 50.0 -> "Telephoto"
      else -> "Main Back"
    }

    val details = buildList {
      if (equivalent35mm != null) {
        add("${equivalent35mm.toInt()}mm eq")
      }
      if (horizontalFov != null) {
        add("${horizontalFov.toInt()}° FOV")
      }
      if (minimumFocusDistance >= 8f) {
        add("close focus")
      }
    }

    return if (details.isEmpty()) {
      baseLabel
    } else {
      "$baseLabel (${details.joinToString(", ")})"
    }
  }

  private fun uniquifyCameraLabels(cameras: List<CameraDescriptor>): List<CameraDescriptor> {
    val counts = cameras.groupingBy { it.label }.eachCount()
    val running = mutableMapOf<String, Int>()

    return cameras.map { descriptor ->
      val total = counts[descriptor.label] ?: 1
      if (total <= 1) {
        descriptor
      } else {
        val index = (running[descriptor.label] ?: 0) + 1
        running[descriptor.label] = index
        descriptor.copy(label = "${descriptor.label} $index")
      }
    }
  }

  private fun computeEquivalent35mm(sensorSize: SizeF?, focalLengthMm: Float?): Double? {
    if (sensorSize == null || focalLengthMm == null || focalLengthMm <= 0f) {
      return null
    }

    val sensorDiagonal = kotlin.math.sqrt(
      sensorSize.width.toDouble() * sensorSize.width.toDouble() +
        sensorSize.height.toDouble() * sensorSize.height.toDouble()
    )
    if (sensorDiagonal <= 0.0) {
      return null
    }

    return focalLengthMm * (43.266615305567875 / sensorDiagonal)
  }

  private fun computeHorizontalFovDegrees(sensorSize: SizeF?, focalLengthMm: Float?): Double? {
    if (sensorSize == null || focalLengthMm == null || focalLengthMm <= 0f) {
      return null
    }

    val radians = 2.0 * kotlin.math.atan2(sensorSize.width / 2.0, focalLengthMm.toDouble())
    return Math.toDegrees(radians)
  }

  private fun getHighSpeedRangesBySize(map: StreamConfigurationMap): Map<String, List<Int>> {
    return try {
      map.highSpeedVideoSizes
        ?.associate { size ->
          val fpsValues = map.getHighSpeedVideoFpsRangesFor(size)
            .flatMap { listOf(it.lower, it.upper) }
            .filter { it in 24..60 }
            .distinct()
            .sorted()
          sizeKey(size) to fpsValues
        }
        ?: emptyMap()
    } catch (_: Exception) {
      emptyMap()
    }
  }

  private fun sizeKey(size: Size): String {
    return "${size.width}x${size.height}"
  }
}
