package com.anonymous.Lehomeepisoderecorderapp

import java.io.InputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.ArrayDeque
import java.util.concurrent.locks.ReentrantLock
import kotlin.concurrent.withLock
import kotlin.math.min

private const val STREAM_MAGIC = "LHM1"
private const val CONFIG_TYPE = 1
private const val FRAME_TYPE = 2
private const val MAX_EVENTS = 180

data class EncodedStreamConfig(
  val codec: String,
  val height: Int,
  val width: Int,
)

private data class StreamEvent(
  val chunk: ByteArray,
  val version: Long,
)

class EncodedStreamBroadcaster {
  private val lock = ReentrantLock()
  private val condition = lock.newCondition()
  private val events = ArrayDeque<StreamEvent>()
  private var currentConfig: ByteArray? = null
  private var version: Long = 0

  fun reset() {
    lock.withLock {
      events.clear()
      currentConfig = null
      version += 1
      condition.signalAll()
    }
  }

  fun updateConfig(config: EncodedStreamConfig) {
    val header = """{"type":"config","codec":"${config.codec}","width":${config.width},"height":${config.height}}"""
      .toByteArray(Charsets.UTF_8)
    val chunk = buildChunk(CONFIG_TYPE, header, null)

    lock.withLock {
      currentConfig = chunk
      pushEventLocked(chunk)
    }
  }

  fun updateFrame(frame: ByteArray, timestampUs: Long, keyFrame: Boolean) {
    val header = """{"type":"frame","timestampUs":$timestampUs,"keyFrame":$keyFrame}"""
      .toByteArray(Charsets.UTF_8)
    val chunk = buildChunk(FRAME_TYPE, header, frame)

    lock.withLock {
      pushEventLocked(chunk)
    }
  }

  fun createStreamInputStream(): InputStream {
    return object : InputStream() {
      private var closed = false
      private var chunk = ByteArray(0)
      private var offset = 0
      private var localVersion = 0L
      private var sentConfig = false

      override fun read(): Int {
        val one = ByteArray(1)
        val count = read(one, 0, 1)
        return if (count == -1) -1 else one[0].toInt() and 0xff
      }

      override fun read(buffer: ByteArray, off: Int, len: Int): Int {
        if (closed) {
          return -1
        }

        if (offset >= chunk.size) {
          val nextChunk = waitForNextChunk() ?: return -1
          localVersion = nextChunk.first
          chunk = nextChunk.second
          offset = 0
        }

        val count = min(len, chunk.size - offset)
        System.arraycopy(chunk, offset, buffer, off, count)
        offset += count
        return count
      }

      override fun close() {
        closed = true
        lock.withLock {
          condition.signalAll()
        }
      }

      private fun waitForNextChunk(): Pair<Long, ByteArray>? {
        lock.withLock {
          if (!sentConfig) {
            val configChunk = currentConfig
            if (configChunk != null) {
              sentConfig = true
              return version to configChunk
            }
          }

          while (!closed) {
            val oldestVersion = events.firstOrNull()?.version
            if (oldestVersion != null && localVersion < oldestVersion - 1) {
              localVersion = oldestVersion - 1
            }

            val nextEvent = events.firstOrNull { it.version > localVersion }
            if (nextEvent != null) {
              return nextEvent.version to nextEvent.chunk
            }

            condition.await()
          }

          return null
        }
      }
    }
  }

  private fun pushEventLocked(chunk: ByteArray) {
    version += 1
    events.addLast(StreamEvent(chunk = chunk, version = version))
    while (events.size > MAX_EVENTS) {
      events.removeFirst()
    }
    condition.signalAll()
  }

  private fun buildChunk(type: Int, header: ByteArray, payload: ByteArray?): ByteArray {
    val payloadLength = payload?.size ?: 0
    val prefix = ByteBuffer.allocate(13)
      .order(ByteOrder.BIG_ENDIAN)
      .put(STREAM_MAGIC.toByteArray(Charsets.US_ASCII))
      .put(type.toByte())
      .putInt(header.size)
      .putInt(payloadLength)
      .array()
    val chunk = ByteArray(prefix.size + header.size + payloadLength)
    System.arraycopy(prefix, 0, chunk, 0, prefix.size)
    System.arraycopy(header, 0, chunk, prefix.size, header.size)
    if (payload != null) {
      System.arraycopy(payload, 0, chunk, prefix.size + header.size, payload.size)
    }
    return chunk
  }
}
