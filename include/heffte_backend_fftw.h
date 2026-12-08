/*
    -- heFFTe --
       Univ. of Tennessee, Knoxville
       @date
*/

#ifndef HEFFTE_BACKEND_FFTW_H
#define HEFFTE_BACKEND_FFTW_H

#include "heffte_r2r_executor.h"

#ifdef Heffte_ENABLE_FFTW

#include "fftw3.h"

/*!
 * \ingroup fft3d
 * \addtogroup hefftefftw Backend fftw3
 *
 * Wrappers and template specializations related to the FFTW backend.
 * Requires CMake option:
 * \code
 *  -D Heffte_ENABLE_FFTW=ON
 * \endcode
 */

namespace heffte{

namespace backend{
    /*!
     * \ingroup hefftefftw
     * \brief Indicate that the FFTW backend has been enabled.
     */
    template<> struct is_enabled<fftw> : std::true_type{};

    /*!
     * \ingroup hefftefftw
     * \brief Indicate that the cos() transform using the FFTW backend has been enabled.
     */
    template<> struct is_enabled<fftw_cos> : std::true_type{};
    /*!
     * \ingroup hefftefftw
     * \brief Indicate that the cos() transform using the FFTW backend has been enabled.
     */
    template<> struct is_enabled<fftw_sin> : std::true_type{};
    /*!
     * \ingroup hefftefftw
     * \brief Indicate that the cos() transform type II using the FFTW backend has been enabled.
     */
    template<> struct is_enabled<fftw_cos1> : std::true_type{};
    /*!
     * \ingroup hefftefftw
     * \brief Indicate that the cos() transform type II using the FFTW backend has been enabled.
     */
    template<> struct is_enabled<fftw_sin1> : std::true_type{};

// Specialization is not necessary since the default behavior assumes CPU parameters.
//     template<>
//     struct buffer_traits<fftw>{
//         using location = tag::cpu;
//         template<typename T> using container = std::vector<T>;
//     };
#ifndef Heffte_ENABLE_MKL
    /*!
     * \ingroup hefftefftw
     * \brief Make FFTW the default CPU backend, if MKL is not enabled.
     */
    template<> struct default_backend<tag::cpu> {
        using type = fftw;
    };
#endif
}

/*!
 * \ingroup hefftefftw
 * \brief Simple implementation of C++-14 std::exchange
 */
template<typename T, typename U>
T simple_exchange(T& obj, U new_value) noexcept
{
    T old_value = std::move(obj);
    obj = new_value;
    return old_value;
}

/*!
 * \ingroup hefftefftw
 * \brief Recognize the FFTW single precision complex type.
 */
template<> struct is_ccomplex<fftwf_complex> : std::true_type{};
/*!
 * \ingroup hefftefftw
 * \brief Recognize the FFTW double precision complex type.
 */
template<> struct is_zcomplex<fftw_complex> : std::true_type{};

/*!
 * \ingroup hefftefftw
 * \brief Base plan for fftw, using only the specialization for float and double complex.
 *
 * FFTW3 library uses plans for forward and backward fft transforms.
 * The specializations to this struct will wrap around such plans and provide RAII style
 * of memory management and simple constructors that take inputs suitable to HeFFTe.
 */
template<typename, direction> struct plan_fftw{};

/*!
 * \ingroup hefftefftw
 * \brief Plan for the single precision complex transform.
 *
 * \tparam dir indicates a forward or backward transform
 */
template<direction dir>
struct plan_fftw<std::complex<float>, dir>{
    //! \brief Disallow copy, since object manage a pointer
    plan_fftw(plan_fftw const &) = delete;
    //! \brief Disallow copy, since object manage a pointer
    plan_fftw &operator = (plan_fftw const &) = delete;

    //! \brief Can move the pointer
    plan_fftw(plan_fftw &&other)
        : plan(simple_exchange(other.plan, nullptr)), align(other.align)
    {}
    //! \brief Can move the pointer
    plan_fftw &operator = (plan_fftw &&other) {
        plan_fftw<std::complex<float>, dir> tmp(std::move(other));
        std::swap(plan, tmp.plan);
        std::swap(align, tmp.align);
    }
    /*!
     * \brief Constructor, takes inputs identical to fftwf_plan_many_dft().
     *
     * \param size is the number of entries in a 1-D transform
     * \param howmanyffts is the number of transforms in the batch
     * \param stride is the distance between entries of the same transform
     * \param dist is the distance between the first entries of consecutive sequences
     * \param data is the array on which the transform will be called, or has the same alignment
     * \param fftw_align is the alignment of \b data as reported by fftwf_alignment_of()
     */
    plan_fftw(int size, int howmanyffts, int stride, int dist, std::complex<float> *data, int fftw_align)
        : plan(fftwf_plan_many_dft(1, &size, howmanyffts,
                                   reinterpret_cast<fftwf_complex *>(data), nullptr, stride, dist,
                                   reinterpret_cast<fftwf_complex *>(data), nullptr, stride, dist,
                                   (dir == direction::forward) ? FFTW_FORWARD : FFTW_BACKWARD, FFTW_ESTIMATE
                                  )),
          align(fftw_align)
        {}
    /*!
     * \brief Constructor, takes inputs identical to fftwf_plan_many_dft().
     *
     * \param size1 is the number of entries in a 2-D transform, dimension 1
     * \param size2 is the number of entries in a 2-D transform, dimension 2
     * \param embed is the size of the leading dimensions of the data array
     * \param howmanyffts is the number of transforms in the batch
     * \param stride is the distance between entries of the same transform
     * \param dist is the distance between the first entries of consecutive sequences
     * \param data is the array on which the transform will be called, or has the same alignment
     * \param fftw_align is the alignment of \b data as reported by fftwf_alignment_of()
     */
    plan_fftw(int size1, int size2, std::array<int, 2> const &embed,
              int howmanyffts, int stride, int dist, std::complex<float> *data, int fftw_align)
        : align(fftw_align)
    {
        std::array<int, 2> size = {size2, size1};

        fftwf_complex *fdata = reinterpret_cast<fftwf_complex *>(data);

        if (embed[0] == 0 and embed[1] == 0){
            plan = fftwf_plan_many_dft(2, size.data(), howmanyffts, fdata, nullptr, stride, dist,
                                       fdata, nullptr, stride, dist,
                                       (dir == direction::forward) ? FFTW_FORWARD : FFTW_BACKWARD, FFTW_ESTIMATE
                                       );
        }else{
            plan = fftwf_plan_many_dft(2, size.data(), howmanyffts, fdata, embed.data(), stride, dist,
                                       fdata, embed.data(), stride, dist,
                                       (dir == direction::forward) ? FFTW_FORWARD : FFTW_BACKWARD, FFTW_ESTIMATE
                                      );
        }
    }
    /*!
     * \brief Constructor, takes inputs identical to fftwf_plan_many_dft().
     *
     * \param size1 is the number of entries in a 3-D transform, dimension 1
     * \param size2 is the number of entries in a 3-D transform, dimension 2
     * \param size2 is the number of entries in a 3D transform, dimension 3
     * \param data is the vector on which the transform will be called, or has the same alignment
     * \param fftw_align is the alignment of \b data as reported by fftwf_alignment_of()
     */
    plan_fftw(int size1, int size2, int size3, std::complex<float> *data, int fftw_align)
        : align(fftw_align)
    {
        std::array<int, 3> size = {size3, size2, size1};
        fftwf_complex *fdata = reinterpret_cast<fftwf_complex *>(data);
        plan = fftwf_plan_many_dft(3, size.data(), 1, fdata, nullptr, 1, 1, fdata, nullptr, 1, 1,
                                   (dir == direction::forward) ? FFTW_FORWARD : FFTW_BACKWARD, FFTW_ESTIMATE);
    }
    //! \brief Destructor, deletes the plan.
    ~plan_fftw(){ if (plan != nullptr) fftwf_destroy_plan(plan); }
    //! \brief Custom conversion to the FFTW3 plan.
    operator fftwf_plan() const{ return plan; }
    //! \brief The FFTW3 opaque structure (pointer to struct).
    fftwf_plan plan = nullptr;
    //! \brief Alignment for the specific plan
    int align;
};
/*!
 * \ingroup hefftefftw
 * \brief Specialization for double complex.
 */
template<direction dir>
struct plan_fftw<std::complex<double>, dir>{
    //! \brief Disallow copy, since object manage a pointer
    plan_fftw(plan_fftw const &) = delete;
    //! \brief Disallow copy, since object manage a pointer
    plan_fftw &operator = (plan_fftw const &) = delete;

    //! \brief Can move the pointer
    plan_fftw(plan_fftw &&other)
        : plan(simple_exchange(other.plan, nullptr)), align(other.align)
    {}
    //! \brief Can move the pointer
    plan_fftw &operator = (plan_fftw &&other) {
        plan_fftw<std::complex<double>, dir> tmp(std::move(other));
        std::swap(plan, tmp.plan);
        std::swap(align, tmp.align);
    }

    //! \brief Identical to the float-complex specialization.
    plan_fftw(int size, int howmanyffts, int stride, int dist, std::complex<double> *data, int fftw_align)
        : plan(fftw_plan_many_dft(1, &size, howmanyffts,
                                  reinterpret_cast<fftw_complex *>(data), nullptr, stride, dist,
                                  reinterpret_cast<fftw_complex *>(data), nullptr, stride, dist,
                                  (dir == direction::forward) ? FFTW_FORWARD : FFTW_BACKWARD, FFTW_ESTIMATE
                                 )),
        align(fftw_align)
        {}
    //! \brief Identical to the float-complex specialization.
    plan_fftw(int size1, int size2, std::array<int, 2> const &embed,
              int howmanyffts, int stride, int dist, std::complex<double> *data, int fftw_align)
        : align(fftw_align)
    {
        std::array<int, 2> size = {size2, size1};

        fftw_complex *ddata = reinterpret_cast<fftw_complex *>(data);

        if (embed[0] == 0 and embed[1] == 0){
            plan = fftw_plan_many_dft(2, size.data(), howmanyffts, ddata, nullptr, stride, dist,
                                      ddata, nullptr, stride, dist,
                                      (dir == direction::forward) ? FFTW_FORWARD : FFTW_BACKWARD, FFTW_ESTIMATE
                                     );
        }else{
            plan = fftw_plan_many_dft(2, size.data(), howmanyffts, ddata, embed.data(), stride, dist,
                                      ddata, embed.data(), stride, dist,
                                      (dir == direction::forward) ? FFTW_FORWARD : FFTW_BACKWARD, FFTW_ESTIMATE
                                     );
        }
    }
    //! \brief Identical to the float-complex specialization.
    plan_fftw(int size1, int size2, int size3, std::complex<double> *data, int fftw_align)
        : align(fftw_align)
    {
        std::array<int, 3> size = {size3, size2, size1};
        fftw_complex *ddata = reinterpret_cast<fftw_complex *>(data);
        plan = fftw_plan_many_dft(3, size.data(), 1, ddata, nullptr, 1, 1, ddata, nullptr, 1, 1,
                                  (dir == direction::forward) ? FFTW_FORWARD : FFTW_BACKWARD, FFTW_ESTIMATE);
    }
    //! \brief Identical to the float-complex specialization.
    ~plan_fftw(){ if (plan != nullptr) fftw_destroy_plan(plan); }
    //! \brief Identical to the float-complex specialization.
    operator fftw_plan() const{ return plan; }
    //! \brief Identical to the float-complex specialization.
    fftw_plan plan = nullptr;
    //! \brief Alignment for the specific plan
    int align;
};

/*!
 * \ingroup hefftefftw
 * \brief Wrapper around the FFTW3 API.
 *
 * A single class that manages the plans and executions of fftw3
 * so that a single API is provided for all backends.
 * The executor operates on a box and performs 1-D FFTs
 * for the given dimension.
 * The class silently manages the plans and buffers needed
 * for the different types.
 * All input and output arrays must have size equal to the box.
 */
class fftw_executor : public executor_base{
public:
    //! \brief Bring forth method that have not been overloaded.
    using executor_base::forward;
    //! \brief Bring forth method that have not been overloaded.
    using executor_base::backward;
    //! \brief Bring forth method that have not been overloaded.
    using executor_base::complex_size;
    //! \brief Constructor, specifies the box and dimension.
    template<typename index>
    fftw_executor(void*, box3d<index> const box, int dimension) :
        size(box.size[dimension]), size2(0),
        howmanyffts(fft1d_get_howmany(box, dimension)),
        stride(fft1d_get_stride(box, dimension)),
        dist((dimension == box.order[0]) ? size : 1),
        blocks((dimension == box.order[1]) ? box.osize(2) : 1),
        block_stride(box.osize(0) * box.osize(1)),
        total_size(box.count()),
        embed({0, 0})
    {}
    //! \brief Merges two FFTs into one.
    template<typename index>
    fftw_executor(void*, box3d<index> const box, int dir1, int dir2) :
        blocks(1), block_stride(0), total_size(box.count()), embed({0, 0})
    {
        int odir1 = box.find_order(dir1);
        int odir2 = box.find_order(dir2);

        if (std::min(odir1, odir2) == 0 and std::max(odir1, odir2) == 1){
            size = box.osize(0);
            size2 = box.osize(1);
            stride = 1;
            dist = size * size2;
            howmanyffts = box.osize(2);
        }else if (std::min(odir1, odir2) == 1 and std::max(odir1, odir2) == 2){
            size = box.osize(1);
            size2 = box.osize(2);
            stride = box.osize(0);
            dist = 1;
            howmanyffts = box.osize(0);
        }else{ // case of directions (0, 2)
            size = box.osize(0);
            size2 = box.osize(2);
            stride = 1;
            dist = size;
            embed = {static_cast<int>(box.osize(2)), static_cast<int>(box.osize(1) * box.osize(0))};
            howmanyffts = box.osize(1);
        }
    }
    //! \brief Merges three FFTs into one.
    template<typename index>
    fftw_executor(void*, box3d<index> const box) :
        size(box.size[0]), size2(box.size[1]), howmanyffts(box.osize(2)),
        stride(0), dist(0),
        blocks(1), block_stride(0),
        total_size(box.count()),
        embed({0, 0})
    {}

    //! \brief Forward fft, float-complex case.
    void forward(std::complex<float> data[], std::complex<float>*) const override{
        execute(cforward, data);
    }
    //! \brief Backward fft, float-complex case.
    void backward(std::complex<float> data[], std::complex<float>*) const override{
        execute(cbackward, data);
    }
    //! \brief Forward fft, double-complex case.
    void forward(std::complex<double> data[], std::complex<double>*) const override{
        execute(zforward, data);
    }
    //! \brief Backward fft, double-complex case.
    void backward(std::complex<double> data[], std::complex<double>*) const override{
        execute(zbackward, data);
    }

    //! \brief Converts the real data to complex and performs float-complex forward transform.
    void forward(float const indata[], std::complex<float> outdata[], std::complex<float> *workspace) const override{
        for(int i=0; i<total_size; i++) outdata[i] = std::complex<float>(indata[i]);
        forward(outdata, workspace);
    }
    //! \brief Performs backward float-complex transform and truncates the complex part of the result.
    void backward(std::complex<float> indata[], float outdata[], std::complex<float> *workspace) const override{
        backward(indata, workspace);
        for(int i=0; i<total_size; i++) outdata[i] = std::real(indata[i]);
    }
    //! \brief Converts the real data to complex and performs double-complex forward transform.
    void forward(double const indata[], std::complex<double> outdata[], std::complex<double> *workspace) const override{
        for(int i=0; i<total_size; i++) outdata[i] = std::complex<double>(indata[i]);
        forward(outdata, workspace);
    }
    //! \brief Performs backward double-complex transform and truncates the complex part of the result.
    void backward(std::complex<double> indata[], double outdata[], std::complex<double> *workspace) const override{
        backward(indata, workspace);
        for(int i=0; i<total_size; i++) outdata[i] = std::real(indata[i]);
    }

    //! \brief Returns the size of the box.
    int box_size() const override{ return total_size; }
    //! \brief Return the size of the needed workspace.
    size_t workspace_size() const override{ return 0; }

private:
    /*!
     * \brief Template execute for the given direction and list of plans
     *
     * The list is needed to keep track of the plan alignments, depending on the way that
     * FFTW has been compiled, the may be only one plan in the list corresponding to alignment 0.
     * But multiple alignments may be present.
     */
    template<typename scalar_type, direction dir>
    void execute(std::vector<plan_fftw<scalar_type, dir>> &list, scalar_type data[]) const{
        // default plan, using the alignment of data, take an integer index in case of realloc
        size_t const iplan = get_plan(list, data);
        execute_dft(list[iplan], data);
        // if using multiple blocks, check the alignment of each block
        for(int i=1; i<blocks; i++){
            scalar_type* block_data = data + i * block_stride;
            int const align = get_fftw_align(block_data);
            if (align != list[iplan].align) { // the block-shift resulted in new alignment
                size_t const iplan2 = get_plan(list, block_data, align);
                execute_dft(list[iplan2], block_data);
            } else
                // the block has the same alignment, can reuse
                execute_dft(list[iplan], block_data);
        }
    }
    //! \brief Overload for easy access to fftwf_execute_dft()
    static void execute_dft(fftwf_plan const &plan, std::complex<float> data[]) {
        fftwf_complex *fdata = reinterpret_cast<fftwf_complex *>(data);
        fftwf_execute_dft(plan, fdata, fdata);
    }
    //! \brief Overload for easy access to fftw_execute_dft()
    static void execute_dft(fftw_plan const &plan, std::complex<double> data[]) {
        fftw_complex *ddata = reinterpret_cast<fftw_complex *>(data);
        fftw_execute_dft(plan, ddata, ddata);
    }
    //! \brief Overload for easy access to fftwf_alignment_of()
    static int get_fftw_align(std::complex<float> data[]) {
        return fftwf_alignment_of(reinterpret_cast<float *>(data));
    }
    //! \brief Overload for easy access to fftw_alignment_of()
    static int get_fftw_align(std::complex<double> data[]) {
        return fftw_alignment_of(reinterpret_cast<double *>(data));
    }
    //! \brief Linear search for a plan with given alignment, adds a new plan if needed
    template<typename scalar_type, direction dir>
    size_t get_plan(std::vector<plan_fftw<scalar_type, dir>> &list,
                    scalar_type *data, int align_guess = -1) const
    {
        int const align = (align_guess >= 0) ? align_guess : get_fftw_align(data);

        for (size_t i = 0; i < list.size(); i++)
            if (list[i].align == align)
                return i;

        if (dist == 0)
            list.emplace_back(size, size2, howmanyffts, data, align);
        else if (size2 == 0)
            list.emplace_back(size, howmanyffts, stride, dist, data, align);
        else
            list.emplace_back(size, size2, embed, howmanyffts, stride, dist, data, align);

        return list.size() - 1;
    }

    int size, size2, howmanyffts, stride, dist, blocks, block_stride, total_size;
    std::array<int, 2> embed;
    mutable std::vector<plan_fftw<std::complex<float>, direction::forward>> cforward;
    mutable std::vector<plan_fftw<std::complex<float>, direction::backward>> cbackward;
    mutable std::vector<plan_fftw<std::complex<double>, direction::forward>> zforward;
    mutable std::vector<plan_fftw<std::complex<double>, direction::backward>> zbackward;
};

/*!
 * \ingroup hefftefftw
 * \brief Specialization for r2c single precision.
 */
template<direction dir>
struct plan_fftw<float, dir>{
    //! \brief Disallow copy, since object manage a pointer
    plan_fftw(plan_fftw const &) = delete;
    //! \brief Disallow copy, since object manage a pointer
    plan_fftw &operator = (plan_fftw const &) = delete;

    //! \brief Can move the pointer
    plan_fftw(plan_fftw &&other)
        : plan(simple_exchange(other.plan, nullptr)), ialign(other.ialign), oalign(other.oalign)
    {}
    //! \brief Can move the pointer
    plan_fftw &operator = (plan_fftw &&other) {
        plan_fftw<float, dir> tmp(std::move(other));
        std::swap(plan, tmp.plan);
        std::swap(ialign, tmp.ialign);
        std::swap(oalign, tmp.oalign);
    }
    /*!
     * \brief Constructor taking into account the different sizes for the real and complex parts.
     *
     * \param size is the number of entries in a 1-D transform
     * \param howmanyffts is the number of transforms in the batch
     * \param stride is the distance between entries of the same transform
     * \param rdist is the distance between the first entries of consecutive sequences in the real sequences
     * \param cdist is the distance between the first entries of consecutive sequences in the complex sequences
     * \param in is the input on which the transform will be called, or has the same alignment
     * \param out is the output on which the transform will be called, or has the same alignment
     * \param in_align is the alignment of \b in as reported by fftwf_alignment_of()
     * \param out_align is the alignment of \b out as reported by fftwf_alignment_of()
     */
    plan_fftw(int size, int howmanyffts, int stride, int rdist, int cdist,
              float const *in, std::complex<float> *out, int in_align, int out_align)
        : plan(fftwf_plan_many_dft_r2c(1, &size, howmanyffts,
                                       const_cast<float *>(in), nullptr, stride, rdist,
                                       reinterpret_cast<fftwf_complex *>(out), nullptr, stride, cdist,
                                       FFTW_ESTIMATE
                                       )),
          ialign(in_align), oalign(out_align)
        {
            static_assert(dir == direction::forward, "float -> std::complex<float> requires forward transform");
        }
    //! \brief Overload for the backward case
    plan_fftw(int size, int howmanyffts, int stride, int rdist, int cdist,
              std::complex<float> const *in, float *out, int in_align, int out_align)
        : plan(fftwf_plan_many_dft_c2r(1, &size, howmanyffts,
                                       const_cast<fftwf_complex *>(reinterpret_cast<fftwf_complex const *>(in)), nullptr, stride, cdist,
                                       out, nullptr, stride, rdist,
                                       FFTW_ESTIMATE
                                       )),
          ialign(in_align), oalign(out_align)
        {
            static_assert(dir == direction::backward, "std::complex<float> -> float requires backward transform");
        }
    //! \brief Identical to the float-complex specialization.
    ~plan_fftw(){ if (plan != nullptr) fftwf_destroy_plan(plan); }
    //! \brief Identical to the float-complex specialization.
    operator fftwf_plan() const{ return plan; }
    //! \brief returns true if this matches the given alignment values
    bool is_aligned(int in_candidate, int out_candidate) const {
        return (in_candidate == ialign and out_candidate == oalign);
    }
    //! \brief Identical to the float-complex specialization.
    fftwf_plan plan = nullptr;
    //! \brief In-alignment
    int ialign;
    //! \brief Out-alignment
    int oalign;
};
/*!
 * \ingroup hefftefftw
 * \brief Specialization for r2c double precision.
 */
template<direction dir>
struct plan_fftw<double, dir>{
    //! \brief Disallow copy, since object manage a pointer
    plan_fftw(plan_fftw const &) = delete;
    //! \brief Disallow copy, since object manage a pointer
    plan_fftw &operator = (plan_fftw const &) = delete;

    //! \brief Can move the pointer
    plan_fftw(plan_fftw &&other)
        : plan(simple_exchange(other.plan, nullptr)), ialign(other.ialign), oalign(other.oalign)
    {}
    //! \brief Can move the pointer
    plan_fftw &operator = (plan_fftw &&other) {
        plan_fftw<double, dir> tmp(std::move(other));
        std::swap(plan, tmp.plan);
        std::swap(ialign, tmp.ialign);
        std::swap(oalign, tmp.oalign);
    }
    //! \brief Identical to the float-complex specialization.
    plan_fftw(int size, int howmanyffts, int stride, int rdist, int cdist,
              double const *in, std::complex<double> *out, int in_align, int out_align)
        : plan(fftw_plan_many_dft_r2c(1, &size, howmanyffts,
                                      const_cast<double *>(in), nullptr, stride, rdist,
                                      reinterpret_cast<fftw_complex *>(out), nullptr, stride, cdist,
                                      FFTW_ESTIMATE
                                      )),
          ialign(in_align), oalign(out_align)
        {
            static_assert(dir == direction::forward, "double -> std::complex<double> requires forward transform");
        }
    //! \brief Overload for the backward case
    plan_fftw(int size, int howmanyffts, int stride, int rdist, int cdist,
              std::complex<double> const *in, double *out, int in_align, int out_align)
        : plan(fftw_plan_many_dft_c2r(1, &size, howmanyffts,
                                      const_cast<fftw_complex *>(reinterpret_cast<fftw_complex const *>(in)), nullptr, stride, cdist,
                                      out, nullptr, stride, rdist,
                                      FFTW_ESTIMATE
                                      )),
          ialign(in_align), oalign(out_align)
        {
            static_assert(dir == direction::backward, "std::complex<double> -> double requires backward transform");
        }
    //! \brief Identical to the float-complex specialization.
    ~plan_fftw(){ if (plan != nullptr) fftw_destroy_plan(plan); }
    //! \brief Identical to the float-complex specialization.
    operator fftw_plan() const{ return plan; }
    //! \brief returns true if this matches the given alignment values
    bool is_aligned(int in_candidate, int out_candidate) const {
        return (in_candidate == ialign and out_candidate == oalign);
    }
    //! \brief Identical to the float-complex specialization.
    fftw_plan plan = nullptr;
    //! \brief In-alignment
    int ialign;
    //! \brief Out-alignment
    int oalign;
};

/*!
 * \ingroup hefftefftw
 * \brief Wrapper to fftw3 API for real-to-complex transform with shortening of the data.
 *
 * Serves the same purpose of heffte::fftw_executor but only real input is accepted
 * and only the unique (non-conjugate) coefficients are computed.
 * All real arrays must have size of real_size() and all complex arrays must have size complex_size().
 */
class fftw_executor_r2c : public executor_base{
public:
    //! \brief Bring forth method that have not been overloaded.
    using executor_base::forward;
    //! \brief Bring forth method that have not been overloaded.
    using executor_base::backward;
    /*!
     * \brief Constructor defines the box and the dimension of reduction.
     *
     * Note that the result sits in the box returned by box.r2c(dimension).
     */
    template<typename index>
    fftw_executor_r2c(void*, box3d<index> const box, int dimension) :
        size(box.size[dimension]),
        howmanyffts(fft1d_get_howmany(box, dimension)),
        stride(fft1d_get_stride(box, dimension)),
        blocks((dimension == box.order[1]) ? box.osize(2) : 1),
        rdist((dimension == box.order[0]) ? size : 1),
        cdist((dimension == box.order[0]) ? size/2 + 1 : 1),
        rblock_stride(box.osize(0) * box.osize(1)),
        cblock_stride(box.osize(0) * (box.osize(1)/2 + 1)),
        rsize(box.count()),
        csize(box.r2c(dimension).count())
    {}

    //! \brief Forward transform, single precision.
    void forward(float const indata[], std::complex<float> outdata[], std::complex<float>*) const override{
        execute(sforward, indata, outdata);
    }
    //! \brief Backward transform, single precision.
    void backward(std::complex<float> indata[], float outdata[], std::complex<float>*) const override{
        execute(sbackward, indata, outdata);
    }
    //! \brief Forward transform, double precision.
    void forward(double const indata[], std::complex<double> outdata[], std::complex<double>*) const override{
        execute(dforward, indata, outdata);
    }
    //! \brief Backward transform, double precision.
    void backward(std::complex<double> indata[], double outdata[], std::complex<double>*) const override{
        execute(dbackward, indata, outdata);
    }

    //! \brief Returns the size of the box with real data.
    int box_size() const override{ return rsize; }
    //! \brief Returns the size of the box with complex coefficients.
    int complex_size() const override{ return csize; }
    //! \brief Return the size of the needed workspace.
    size_t workspace_size() const override{ return 0; }

private:
    /*!
     * \brief Template execute for the given direction and list of plans
     *
     * The list is needed to keep track of the plan alignments, depending on the way that
     * FFTW has been compiled, the may be only one plan in the list corresponding to alignment 0.
     * But multiple alignments may be present.
     */
    template<typename scalar_type, direction dir, typename in_type, typename out_type>
    void execute(std::vector<plan_fftw<scalar_type, dir>> &list, in_type const in[], out_type out[]) const{
        // default plan, using the alignment of data, take an integer index in case of realloc
        size_t const iplan = get_plan(list, in, out);
        execute_dft(list[iplan], in, out);
        // if using multiple blocks, check the alignment of each block
        for(int i=1; i<blocks; i++){
            // since ternaries depend on the template parameter, this should be optimized out
            int const iblock = (dir == direction::forward) ? rblock_stride : cblock_stride;
            int const oblock = (dir == direction::forward) ? cblock_stride : rblock_stride;

            in_type const* in_data = in + i * iblock;
            out_type* out_data     = out + i * oblock;

            int const ialign = get_fftw_align(in_data);
            int const oalign = get_fftw_align(out_data);


            if (list[iplan].is_aligned(ialign, oalign)) {
                // the block has the same alignment, can reuse
                execute_dft(list[iplan], in_data, out_data);
            } else {
                size_t const iplan2 = get_plan(list, in_data, out_data, ialign, oalign);
                execute_dft(list[iplan2], in_data, out_data);
            }
        }
    }

    //! \brief Overload for easy access to fftwf_execute_dft_r2c()
    static void execute_dft(fftwf_plan const &plan, float const in[], std::complex<float> out[]) {
        fftwf_execute_dft_r2c(plan, const_cast<float *>(in), reinterpret_cast<fftwf_complex *>(out));
    }
    //! \brief Overload for easy access to fftwf_execute_dft_c2r()
    static void execute_dft(fftwf_plan const &plan, std::complex<float> const in[], float out[]) {
        fftwf_execute_dft_c2r(plan, const_cast<fftwf_complex *>(reinterpret_cast<fftwf_complex const *>(in)), out);
    }
    //! \brief Overload for easy access to fftwf_execute_dft_r2c()
    static void execute_dft(fftw_plan const &plan, double const in[], std::complex<double> out[]) {
        fftw_execute_dft_r2c(plan, const_cast<double *>(in), reinterpret_cast<fftw_complex *>(out));
    }
    //! \brief Overload for easy access to fftwf_execute_dft_c2r()
    static void execute_dft(fftw_plan const &plan, std::complex<double> const in[], double out[]) {
        fftw_execute_dft_c2r(plan, const_cast<fftw_complex *>(reinterpret_cast<fftw_complex const *>(in)), out);
    }
    //! \brief Overload for easy access to fftwf_alignment_of()
    static int get_fftw_align(float const data[]) {
        return fftwf_alignment_of(const_cast<float *>(reinterpret_cast<float const *>(data)));
    }
    //! \brief Overload for easy access to fftwf_alignment_of()
    static int get_fftw_align(std::complex<float> const data[]) {
        return fftwf_alignment_of(const_cast<float *>(reinterpret_cast<float const *>(data)));
    }
    //! \brief Overload for easy access to fftw_alignment_of()
    static int get_fftw_align(double const data[]) {
        return fftw_alignment_of(const_cast<double *>(reinterpret_cast<double const *>(data)));
    }
    //! \brief Overload for easy access to fftw_alignment_of()
    static int get_fftw_align(std::complex<double> const data[]) {
        return fftw_alignment_of(const_cast<double *>(reinterpret_cast<double const *>(data)));
    }

    //! \brief Linear search for a plan with given alignment, adds a new plan if needed
    template<typename scalar_type, direction dir, typename in_type, typename out_type>
    size_t get_plan(std::vector<plan_fftw<scalar_type, dir>> &list,
                    in_type *in, out_type *out, int inalign = -1, int outalign = -1) const
    {
        int const ialign = (inalign >= 0) ? inalign : get_fftw_align(in);
        int const oalign = (outalign >= 0) ? outalign : get_fftw_align(out);

        for (size_t i = 0; i < list.size(); i++)
            if (list[i].is_aligned(ialign, oalign))
                return i;

        list.emplace_back(size, howmanyffts, stride, rdist, cdist, in, out, ialign, oalign);

        return list.size() - 1;
    }

    int size, howmanyffts, stride, blocks;
    int rdist, cdist, rblock_stride, cblock_stride, rsize, csize;
    mutable std::vector<plan_fftw<float, direction::forward>> sforward;
    mutable std::vector<plan_fftw<float, direction::backward>> sbackward;
    mutable std::vector<plan_fftw<double, direction::forward>> dforward;
    mutable std::vector<plan_fftw<double, direction::backward>> dbackward;
};

/*!
 * \internal
 * \ingroup hefftefftw
 * \brief Wrapper for the single/double precision plan, make and destroy (double precision).
 *
 * \endinternal
 */
template<typename>
struct fftw_r2r_types {
    //! \brief Plan type.
    using plan_type = fftw_plan;
    //! \brief Make the plan.
    template<typename... vars> static plan_type plan_many(vars... args){ return fftw_plan_many_r2r(args...); }
    //! \brief Destructor.
    static void plan_destroy(plan_type p){ fftw_destroy_plan(p); }
};
/*!
 * \internal
 * \ingroup hefftefftw
 * \brief Wrapper for the single/double precision plan, make and destroy (single precision).
 *
 * \endinternal
 */
template<> struct fftw_r2r_types<float> {
    //! \brief Plan type.
    using plan_type = fftwf_plan;
    //! \brief Make the plan.
    template<typename... vars> static plan_type plan_many(vars... args){ return fftwf_plan_many_r2r(args...); }
    //! \brief Destructor.
    static void plan_destroy(plan_type p){ fftwf_destroy_plan(p); }
};
/*!
 * \ingroup hefftefftw
 * \brief Wrapper for the r2r plan to allow for RAII style of management.
 *
 * The plan handles scalar_type as float/double, the preprocessor defines whether to use sin/cos transform,
 * and direction.
 */
template<typename scalar_type, typename preprocessor, direction dir>
struct plan_fftw_r2r{
    //! \brief Identical to the float-complex specialization.
    plan_fftw_r2r(int size, int howmanyffts, int stride, int dist){
        auto kind = make_kind_array<1>();
        plan = fftw_r2r_types<scalar_type>::plan_many(1, &size, howmanyffts, nullptr, nullptr, stride, dist,
                                                      nullptr, nullptr, stride, dist, kind.data(), FFTW_ESTIMATE);
    }
    //! \brief Identical to the float-complex specialization.
    plan_fftw_r2r(int size1, int size2, std::array<int, 2> const &embed, int howmanyffts, int stride, int dist){
        std::array<int, 2> size = {size2, size1};
        auto kind = make_kind_array<2>();

        if (embed[0] == 0 and embed[1] == 0){
            plan = fftw_r2r_types<scalar_type>::plan_many(2, size.data(), howmanyffts, nullptr, nullptr, stride, dist,
                                                          nullptr, nullptr, stride, dist, kind.data(), FFTW_ESTIMATE);
        }else{
            plan = fftw_r2r_types<scalar_type>::plan_many(2, size.data(), howmanyffts, nullptr, embed.data(), stride, dist,
                                                          nullptr, embed.data(), stride, dist, kind.data(), FFTW_ESTIMATE);
        }
    }
    //! \brief Identical to the float-complex specialization.
    plan_fftw_r2r(int size1, int size2, int size3){
        std::array<int, 3> size = {size3, size2, size1};
        auto kind = make_kind_array<3>();
        plan = fftw_r2r_types<scalar_type>::plan_many(3, size.data(), 1, nullptr, nullptr, 1, 1, nullptr, nullptr, 1, 1, kind.data(), FFTW_ESTIMATE);
    }
    //! \brief Make the array with the kind of the transform.
    template<size_t dims> static std::array<fftw_r2r_kind, dims> make_kind_array() {
        std::array<fftw_r2r_kind, dims> kind;
        if (std::is_same<preprocessor, cpu_cos_pre_pos_processor>::value) {
            kind[0] = (dir == direction::forward) ? FFTW_REDFT10 : FFTW_REDFT01;
        } else if (std::is_same<preprocessor, cpu_sin_pre_pos_processor>::value) { // sin transform
            kind[0] = (dir == direction::forward) ? FFTW_RODFT10 : FFTW_RODFT01;
        } else if (std::is_same<preprocessor, cpu_cos1_pre_pos_processor>::value) {
            kind[0] = FFTW_REDFT00;
        } else if (std::is_same<preprocessor, cpu_sin1_pre_pos_processor>::value) { // sin transform
            kind[0] = FFTW_RODFT00;
        }
        for(size_t i=1; i<kind.size(); i++) kind[i] = kind[0];
        return kind;
    }
    //! \brief Identical to the other specialization.
    ~plan_fftw_r2r(){ fftw_r2r_types<scalar_type>::plan_destroy(plan); }
    //! \brief Automatically converts to the correct plan type.
    operator typename fftw_r2r_types<scalar_type>::plan_type() const{ return plan; }
    //! \brief The actual fftw plan.
    typename fftw_r2r_types<scalar_type>::plan_type plan;
};
template<typename prepost_processor> struct real2real_executor<backend::fftw, prepost_processor> : public executor_base{
    //! \brief Construct a plan for batch 1D transforms.
    template<typename index>
    real2real_executor(void*, box3d<index> const box, int dimension) :
        size(box.size[dimension]), size2(0),
        howmanyffts(fft1d_get_howmany(box, dimension)),
        stride(fft1d_get_stride(box, dimension)),
        dist((dimension == box.order[0]) ? size : 1),
        blocks((dimension == box.order[1]) ? box.osize(2) : 1),
        block_stride(box.osize(0) * box.osize(1)),
        total_size(box.count()),
        embed({0, 0})
    {}
    //! \brief Construct a plan for batch 2D transforms, not implemented currently.
    template<typename index>
    real2real_executor(void*, box3d<index> const box, int dir1, int dir2) :
        size(box.osize(std::min(box.find_order(dir1), box.find_order(dir2)))),
        size2(box.osize(std::max(box.find_order(dir1), box.find_order(dir2)))),
        blocks(1), block_stride(0), total_size(box.count()), embed({0, 0})
    {
        int odir1 = box.find_order(dir1);
        int odir2 = box.find_order(dir2);

        if (std::min(odir1, odir2) == 0 and std::max(odir1, odir2) == 1){
            stride = 1;
            dist = size * size2;
            howmanyffts = box.osize(2);
        }else if (std::min(odir1, odir2) == 1 and std::max(odir1, odir2) == 2){
            stride = box.osize(0);
            dist = 1;
            howmanyffts = box.osize(0);
        }else{ // case of directions (0, 2)
            stride = 1;
            dist = size;
            embed = {static_cast<int>(box.osize(2)), static_cast<int>(box.osize(1) * box.osize(0))};
            howmanyffts = box.osize(1);
        }
    }
    //! \brief Construct a plan for a single 3D transform, not implemented currently.
    template<typename index>
    real2real_executor(void*, box3d<index> const box) :
        size(box.size[0]), size2(box.size[1]), howmanyffts(box.size[2]),
        stride(0), dist(0),
        blocks(1), block_stride(0),
        total_size(box.count()),
        embed({0, 0})
    {}

    //! \brief Returns the size of the box.
    int box_size() const override{ return total_size; }
    //! \brief Returns the size of the box.
    size_t workspace_size() const override{
        return 0;
    }
    //! \brief Forward r2r, single precision.
    virtual void forward(float data[], float*) const override{
        make_plan(sforward);
        for(int i=0; i<blocks; i++){
            fftwf_execute_r2r(*sforward, data + i * block_stride, data + i * block_stride);
        }
    }
    //! \brief Forward r2r, double precision.
    virtual void forward(double data[], double*) const override{
        make_plan(dforward);
        for(int i=0; i<blocks; i++){
            fftw_execute_r2r(*dforward, data + i * block_stride, data + i * block_stride);
        }
    }
    //! \brief Backward r2r, single precision.
    virtual void backward(float data[], float*) const override{
        make_plan(sbackward);
        for(int i=0; i<blocks; i++){
            fftwf_execute_r2r(*sbackward, data + i * block_stride, data + i * block_stride);
        }
    }
    //! \brief Backward r2r, double precision.
    virtual void backward(double data[], double*) const override{
        make_plan(dbackward);
        for(int i=0; i<blocks; i++){
            fftw_execute_r2r(*dbackward, data + i * block_stride, data + i * block_stride);
        }
    }

private:
    //! \brief Helper template to initialize the plan.
    template<typename scalar_type, direction dir>
    void make_plan(std::unique_ptr<plan_fftw_r2r<scalar_type, prepost_processor, dir>> &plan) const{
        if (not plan){
            if (dist == 0)
                plan = std::unique_ptr<plan_fftw_r2r<scalar_type, prepost_processor, dir>>(new plan_fftw_r2r<scalar_type, prepost_processor, dir>(size, size2, howmanyffts));
            else if (size2 == 0)
                plan = std::unique_ptr<plan_fftw_r2r<scalar_type, prepost_processor, dir>>(new plan_fftw_r2r<scalar_type, prepost_processor, dir>(size, howmanyffts, stride, dist));
            else
                plan = std::unique_ptr<plan_fftw_r2r<scalar_type, prepost_processor, dir>>(new plan_fftw_r2r<scalar_type, prepost_processor, dir>(size, size2, embed, howmanyffts, stride, dist));
        }
    }

    int size, size2, howmanyffts, stride, dist, blocks, block_stride, total_size;
    std::array<int, 2> embed;
    mutable std::unique_ptr<plan_fftw_r2r<float, prepost_processor, direction::forward>> sforward;
    mutable std::unique_ptr<plan_fftw_r2r<double, prepost_processor, direction::forward>> dforward;
    mutable std::unique_ptr<plan_fftw_r2r<float, prepost_processor, direction::backward>> sbackward;
    mutable std::unique_ptr<plan_fftw_r2r<double, prepost_processor, direction::backward>> dbackward;
};

/*!
 * \ingroup hefftefftw
 * \brief Helper struct that defines the types and creates instances of one-dimensional executors.
 *
 * The struct is specialized for each backend.
 */
template<> struct one_dim_backend<backend::fftw>{
    //! \brief Defines the complex-to-complex executor.
    using executor = fftw_executor;
    //! \brief Defines the real-to-complex executor.
    using executor_r2c = fftw_executor_r2c;
};

/*!
 * \ingroup hefftefftw
 * \brief Helper struct that defines the types and creates instances of one-dimensional executors.
 *
 * The struct is specialized for each backend.
 */
template<> struct one_dim_backend<backend::fftw_cos>{
    //! \brief Defines the real-to-real executor.
    using executor = real2real_executor<backend::fftw, cpu_cos_pre_pos_processor>;
    //! \brief There is no real-to-complex variant.
    using executor_r2c = void;
};
/*!
 * \ingroup hefftefftw
 * \brief Helper struct that defines the types and creates instances of one-dimensional executors.
 *
 * The struct is specialized for each backend.
 */
template<> struct one_dim_backend<backend::fftw_sin>{
    //! \brief Defines the real-to-real executor.
    using executor = real2real_executor<backend::fftw, cpu_sin_pre_pos_processor>;
    //! \brief There is no real-to-complex variant.
    using executor_r2c = void;
};
/*!
 * \ingroup hefftefftw
 * \brief Helper struct that defines the types and creates instances of one-dimensional executors.
 *
 * The struct is specialized for each backend.
 */
template<> struct one_dim_backend<backend::fftw_cos1>{
    //! \brief Defines the real-to-real executor.
    using executor = real2real_executor<backend::fftw, cpu_cos1_pre_pos_processor>;
    //! \brief There is no real-to-complex variant.
    using executor_r2c = void;
};
/*!
 * \ingroup hefftefftw
 * \brief Helper struct that defines the types and creates instances of one-dimensional executors.
 *
 * The struct is specialized for each backend.
 */
template<> struct one_dim_backend<backend::fftw_sin1>{
    //! \brief Defines the real-to-real executor.
    using executor = real2real_executor<backend::fftw, cpu_sin1_pre_pos_processor>;
    //! \brief There is no real-to-complex variant.
    using executor_r2c = void;
};

/*!
 * \ingroup hefftefftw
 * \brief Sets the default options for the fftw backend.
 */
template<> struct default_plan_options<backend::fftw>{
    //! \brief The reshape operations will also reorder the data.
    static const bool use_reorder = true;
};

/*!
 * \ingroup hefftefftw
 * \brief Sets the default options for the fftw backend.
 */
template<> struct default_plan_options<backend::fftw_cos>{
    //! \brief The reshape operations will also reorder the data.
    static const bool use_reorder = true;
};
/*!
 * \ingroup hefftefftw
 * \brief Sets the default options for the fftw backend.
 */
template<> struct default_plan_options<backend::fftw_sin>{
    //! \brief The reshape operations will also reorder the data.
    static const bool use_reorder = true;
};
/*!
 * \ingroup hefftefftw
 * \brief Sets the default options for the fftw backend.
 */
template<> struct default_plan_options<backend::fftw_cos1>{
    //! \brief The reshape operations will also reorder the data.
    static const bool use_reorder = true;
};
/*!
 * \ingroup hefftefftw
 * \brief Sets the default options for the fftw backend.
 */
template<> struct default_plan_options<backend::fftw_sin1>{
    //! \brief The reshape operations will also reorder the data.
    static const bool use_reorder = true;
};

}

#endif

#endif   /* HEFFTE_BACKEND_FFTW_H */
