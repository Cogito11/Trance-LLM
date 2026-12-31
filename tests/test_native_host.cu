/* CUDA toolkit required to compile. These file and config tests never initialize a GPU. */
#define main trance_cli_main
#include "../trance.cu"
#undef main

int main() {
    Config c;
    defaults(&c);
    DiskHeader h={};
    memcpy(h.magic,MAGIC,sizeof h.magic);
    h.version=VERSION;
    h.dtype=1;
    h.f={c.vocab,c.ctx,c.d,c.layers,c.heads,c.ff,17,1};
    CHECK(valid_header(h) && matches_checkpoint(h.f,c),"valid checkpoint rejected");
    c.ctx++;
    CHECK(!matches_checkpoint(h.f,c),"mismatched context accepted");
    c.ctx--;
    h.f.has_optimizer=0;
    CHECK(!matches_checkpoint(h.f,c),"inference model accepted for resume");
    h.f.has_optimizer=2;
    CHECK(!valid_header(h),"invalid optimizer flag");
    h.f.has_optimizer=1;
    CHECK(!valid_architecture(259,32,4097,1,1,8),"oversized embedding accepted");
    CHECK(!valid_architecture(259,32,32,1,0,8),"missing heads accepted");
    CHECK(!valid_architecture(259,32,32,1,4,0),"empty feed-forward layer accepted");
    CHECK(gs(INT_MAX,256)==8388608,"grid size overflow");

    FILE *file=tmpfile();
    CHECK(file && fwrite(&h,sizeof h,1,file)==1,"cannot create test file");
    rewind(file);
    DiskHeader read={};
    CHECK(!read_model_header(file,read),"truncated model accepted");
    // Count the registered tensors independently of the on-disk size check.
    long parameters=c.vocab*c.d+c.ctx*c.d+2*c.d+c.d*c.vocab+c.vocab;
    parameters+=c.layers*(4*c.d+4*(c.d*c.d+c.d)+2*c.ff*c.d+c.ff+c.d);
    CHECK(fseek(file,sizeof h+12*parameters-1,SEEK_SET)==0 && fputc(0,file)!=EOF,"cannot size test file");
    rewind(file);
    CHECK(read_model_header(file,read) && ftell(file)==sizeof h,"checkpoint length or read position");
    CHECK(fseek(file,0,SEEK_END)==0 && fputc(0,file)!=EOF,"cannot append test byte");
    rewind(file);
    CHECK(!read_model_header(file,read),"extra checkpoint bytes accepted");
    fclose(file);
    puts("Native model and checkpoint checks passed.");
}
