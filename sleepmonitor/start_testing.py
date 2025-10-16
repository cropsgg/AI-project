#!/usr/bin/env python3
"""
SleepMonitor Testing Launcher
Automatically starts the web interface and opens browser
"""

import subprocess
import sys
import time
import webbrowser
import os

def main():
    print("🛏️  SleepMonitor Testing Launcher")
    print("=" * 40)
    
    # Check if we're in the right directory
    if not os.path.exists('src/web_test_interface.py'):
        print("❌ Please run this script from the sleepmonitor directory")
        print("   cd /Users/crops/Desktop/ai_project/sleepmonitor")
        print("   python start_testing.py")
        return
    
    print("🚀 Starting web interface...")
    
    try:
        # Start the web interface in background
        process = subprocess.Popen([
            sys.executable, 'src/web_test_interface.py'
        ], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        
        # Wait a moment for server to start
        print("⏳ Waiting for server to start...")
        time.sleep(3)
        
        # Check if server is running
        try:
            import requests
            response = requests.get('http://localhost:8080', timeout=5)
            if response.status_code == 200:
                print("✅ Web interface started successfully!")
                print("🌐 Opening browser...")
                
                # Open browser
                webbrowser.open('http://localhost:8080')
                
                print("\n🎯 Testing Interface Ready!")
                print("=" * 40)
                print("📱 Web interface: http://localhost:8080")
                print("🛑 Press Ctrl+C to stop the server")
                print("\n💡 Features available:")
                print("   📷 Camera testing for posture detection")
                print("   🎤 Microphone testing for snore detection")
                print("   🖼️ Image/audio file upload testing")
                print("   📊 Real-time results display")
                
                # Keep the script running
                try:
                    process.wait()
                except KeyboardInterrupt:
                    print("\n🛑 Stopping server...")
                    process.terminate()
                    print("✅ Server stopped")
                    
            else:
                print("❌ Server not responding properly")
                process.terminate()
                
        except ImportError:
            print("⚠️  requests library not available, opening browser anyway...")
            webbrowser.open('http://localhost:8080')
            print("🌐 Browser opened to http://localhost:8080")
            print("🛑 Press Ctrl+C to stop the server")
            process.wait()
            
        except Exception as e:
            print(f"❌ Error checking server: {e}")
            print("🌐 Opening browser anyway...")
            webbrowser.open('http://localhost:8080')
            process.wait()
            
    except Exception as e:
        print(f"❌ Error starting web interface: {e}")
        print("\n💡 Alternative: Run manually:")
        print("   python src/web_test_interface.py")
        print("   Then open http://localhost:8080 in your browser")

if __name__ == "__main__":
    main()
