import subprocess

def test_pipeline():
    print("Testing 3D mesh optimization pipeline...")

    # Install dependencies
    print("Installing dependencies...")
    subprocess.run(["pip", "install", "-r", "requirements.txt"])

    # Run the pipeline
    print("Running optimization pipeline...")
    subprocess.run(["python", "optimized_mesh_pipeline.py"])

    # Check output files
    print("Checking output files...")
    if os.path.exists("optimized_texture.obj") and os.path.exists("optimized_texture.png"):
        print("✅ Pipeline completed successfully!")
        print(f"Output files created: optimized_texture.obj, optimized_texture.png")
    else:
        print("❌ Pipeline failed to create output files")

if __name__ == "__main__":
    test_pipeline()